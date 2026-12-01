#include "postgres.h"

#include <float.h>
#include <math.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "access/relscan.h"
#include "fmgr.h"
#include "pgstat.h"
#include "portability/instr_time.h"
#include "storage/lwlock.h"
#include "tier3.h"
#include "utils/builtins.h"
#include "utils/memutils.h"
#include "utils/rel.h"
#include "utils/snapmgr.h"
#include "vector.h"

typedef struct Tier3ScanOpaqueData
{
	bool		first;
	ItemPointerData *results;
	int			nresults;
	int			pos;
	MemoryContext tmpCtx;
}			Tier3ScanOpaqueData;

typedef Tier3ScanOpaqueData * Tier3ScanOpaque;

/* Per-backend stage timings, reported by tier3_stats() */
static int64 stat_queries = 0;
static double stat_pq_ms = 0;
static double stat_sq_ms = 0;

/* MU offload breakdown (tier3.offload != off) */
static int64 stat_mu_queries = 0;
static double stat_mu_prep_us = 0;
static double stat_mu_refine_us = 0;
static double stat_mu_merge_us = 0;
static double stat_mu_read_us = 0;

/*
 * Max-heap on dist, so the root is the worst of the current top-k
 */
static void
HeapSiftDown(Tier3Candidate * heap, int len, int i)
{
	for (;;)
	{
		int			l = 2 * i + 1;
		int			r = l + 1;
		int			largest = i;
		Tier3Candidate tmp;

		if (l < len && heap[l].dist > heap[largest].dist)
			largest = l;
		if (r < len && heap[r].dist > heap[largest].dist)
			largest = r;
		if (largest == i)
			return;

		tmp = heap[i];
		heap[i] = heap[largest];
		heap[largest] = tmp;
		i = largest;
	}
}

static void
HeapSiftUp(Tier3Candidate * heap, int i)
{
	while (i > 0)
	{
		int			parent = (i - 1) / 2;
		Tier3Candidate tmp;

		if (heap[parent].dist >= heap[i].dist)
			return;

		tmp = heap[i];
		heap[i] = heap[parent];
		heap[parent] = tmp;
		i = parent;
	}
}

static int
CompareCandidates(const void *a, const void *b)
{
	float		da = ((const Tier3Candidate *) a)->dist;
	float		db = ((const Tier3Candidate *) b)->dist;

	return (da > db) - (da < db);
}

/*
 * Keep the alpha best in a max-heap of candidates
 */
static inline void
Offer(Tier3Candidate * cands, int *len, int alpha, float d, int64 idx)
{
	if (*len < alpha)
	{
		cands[*len].dist = d;
		cands[*len].idx = idx;
		HeapSiftUp(cands, *len);
		(*len)++;
	}
	else if (d < cands[0].dist)
	{
		cands[0].dist = d;
		cands[0].idx = idx;
		HeapSiftDown(cands, *len, 0);
	}
}

/*
 * PQ ADC over the ids [from, to), skipping tombstones
 */
static void
ScanRange(const uint8 *pq, const ItemPointerData *tids, int m, const float *table,
		  int64 from, int64 to, bool keepsSlots, Tier3Candidate * cands, int *len, int alpha)
{
	for (int64 i = from; i < to; i++)
	{
		const uint8 *codes = pq + i * m;
		float		d = 0;

		for (int s = 0; s < m; s++)
			d += table[s * TIER3_KSUB + codes[s]];

		if (keepsSlots && !ItemPointerIsValid(&tids[i]))
			continue;
		Offer(cands, len, alpha, d, i);
	}
}

/*
 * IVF: scan the lists of the tier3.probes nearest centroids; returns the
 * first id of the post-build tail
 */
static int64
IvfScan(const char *ivf, const float *q, const uint8 *pq, const ItemPointerData *tids,
		int m, const float *table, Tier3Candidate * cands, int *len, int alpha)
{
	const Tier3IvfHeader *hdr = (const Tier3IvfHeader *) ivf;
	const float *centroids = (const float *) (ivf + TIER3_IVF_CENTROIDS_OFF);
	const int64 *offsets = (const int64 *) (ivf + TIER3_IVF_OFFSETS_OFF(hdr));
	int			probes = Min(tier3_probes, hdr->nlists);
	Tier3Candidate *lists = palloc(sizeof(Tier3Candidate) * probes);
	int			nlists = 0;

	for (int c = 0; c < hdr->nlists; c++)
	{
		const float *cc = centroids + (Size) c * hdr->dim;
		float		d = 0;

		for (int j = 0; j < hdr->dim; j++)
		{
			float		diff = q[j] - cc[j];

			d += diff * diff;
		}
		Offer(lists, &nlists, probes, d, c);
	}

	for (int i = 0; i < nlists; i++)
		ScanRange(pq, tids, m, table, offsets[lists[i].idx], offsets[lists[i].idx + 1], true, cands, len, alpha);

	pfree(lists);
	return hdr->n;
}

/*
 * Stage 1: PQ ADC over the DRAM region -> top alpha
 *
 * Flat: scan every code. Graph: walk the HNSW graph with ef = alpha. IVF:
 * scan the probed lists. Both then scan flat the tuples inserted after the
 * build. Tombstoned entries (invalid TID) are never returned.
 */
static int
PqStage(const float *q, int alpha, Tier3Candidate * cands)
{
	int			m = tier3_shared->m;
	int			subdim = tier3_shared->dim / m;
	int64		n = tier3_shared->n;
	const float *codebook = (const float *) (tier3_dram_base + tier3_shared->codebookOff);
	const uint8 *pq = (const uint8 *) (tier3_dram_base + tier3_shared->pqOff);
	const ItemPointerData *tids = (const ItemPointerData *) (tier3_dram_base + tier3_shared->tidsOff);
	float	   *table = palloc(sizeof(float) * m * TIER3_KSUB);
	int64		flatFrom = 0;
	int			len = 0;

	for (int s = 0; s < m; s++)
	{
		const float *qs = q + s * subdim;

		for (int c = 0; c < TIER3_KSUB; c++)
		{
			const float *cc = codebook + ((Size) s * TIER3_KSUB + c) * subdim;
			float		d = 0;

			for (int j = 0; j < subdim; j++)
			{
				float		diff = qs[j] - cc[j];

				d += diff * diff;
			}
			table[s * TIER3_KSUB + c] = d;
		}
	}

	if (tier3_shared->hasGraph)
	{
		const char *graph = tier3_dram_base + tier3_shared->graphOff;
		Tier3Candidate *found = palloc(sizeof(Tier3Candidate) * alpha);
		int			nfound = Tier3GraphSearch(graph, pq, m, table, alpha, found);

		for (int i = 0; i < nfound; i++)
		{
			if (ItemPointerIsValid(&tids[found[i].idx]))
				Offer(cands, &len, alpha, found[i].dist, found[i].idx);
		}
		pfree(found);

		flatFrom = ((const Tier3GraphHeader *) graph)->n;
	}
	else if (tier3_shared->hasIvf)
		flatFrom = IvfScan(tier3_dram_base + tier3_shared->ivfOff, q, pq, tids, m, table, cands, &len, alpha);

	ScanRange(pq, tids, m, table, flatFrom, n, tier3_shared->hasGraph || tier3_shared->hasIvf, cands, &len, alpha);

	pfree(table);
	return len;
}

/*
 * Stage 2: SQ refine, reading codes in place from the CXL region
 *
 * dist = sum_d (q[d] - (min[d] + scale[d] * code))^2
 *      = sum_d scale[d]^2 * (qn[d] - code)^2,  qn[d] = (q[d] - min[d]) / scale[d]
 */
static void
SqRefine(const float *q, Tier3Candidate * cands, int ncands)
{
	int			dim = tier3_shared->dim;
	const float *sqMin = (const float *) (tier3_dram_base + tier3_shared->sqMinOff);
	const float *sqScale = (const float *) (tier3_dram_base + tier3_shared->sqScaleOff);
	const uint8 *sq = (const uint8 *) (tier3_cxl_base + tier3_shared->sqOff);
	float	   *qn = palloc(sizeof(float) * dim);
	float	   *w = palloc(sizeof(float) * dim);

	for (int d = 0; d < dim; d++)
	{
		qn[d] = (q[d] - sqMin[d]) / sqScale[d];
		w[d] = sqScale[d] * sqScale[d];
	}

	for (int i = 0; i < ncands; i++)
	{
		float		dist = 0;

		if (tier3_cxl_scalar_access)
		{
			const volatile uint8 *codes = sq + cands[i].idx * dim;

			for (int d = 0; d < dim; d++)
			{
				float		diff = qn[d] - (float) codes[d];

				dist += w[d] * diff * diff;
			}
		}
		else
		{
			const uint8 *codes = sq + cands[i].idx * dim;

			for (int d = 0; d < dim; d++)
			{
				float		diff = qn[d] - (float) codes[d];

				dist += w[d] * diff * diff;
			}
		}

		cands[i].dist = dist;
	}

	pfree(qn);
	pfree(w);
}

/*
 * Stage 2 with the expanded distance and an int8 query, as AVX-512 VNNI wants
 *
 * dist = norm[id] - st * sum_d T8_d c_d  (+ a per-query constant)
 * t_d = 2 w_d qn_d, st = max|t| / 127, T8_d = round(t_d / st)
 *
 * vpdpbusd multiplies 64 uint8 codes by 64 int8 query values and adds groups
 * of four into 16 int32 lanes in one instruction, so a 128-dim row is two of
 * them plus a reduction. norm[] is computed once when the index is loaded.
 * CPUs without AVX-512 VNNI (the emulator guest) take the scalar int8 loop:
 * same values, so results do not depend on the CPU.
 */
#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void
SqDotVnni(const uint8 *sq, int dim, const int8 *T8, Tier3Candidate * cands, int ncands, int32 *dots)
{
	__mmask64	tail = (dim % 64) ? (((__mmask64) 1 << (dim % 64)) - 1) : 0;
	int			full = dim - dim % 64;

	for (int i = 0; i < ncands; i++)
	{
		const uint8 *c = sq + cands[i].idx * dim;
		__m512i		acc = _mm512_setzero_si512();
		int			d = 0;

		for (; d < full; d += 64)
			acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const void *) (c + d)),
									  _mm512_loadu_si512((const void *) (T8 + d)));
		if (tail)
			acc = _mm512_dpbusd_epi32(acc, _mm512_maskz_loadu_epi8(tail, c + d),
									  _mm512_maskz_loadu_epi8(tail, T8 + d));
		dots[i] = _mm512_reduce_add_epi32(acc);
	}
}
#endif

static void
SqRefineInt8(const float *q, Tier3Candidate * cands, int ncands)
{
	int			dim = tier3_shared->dim;
	const float *sqMin = (const float *) (tier3_dram_base + tier3_shared->sqMinOff);
	const float *sqScale = (const float *) (tier3_dram_base + tier3_shared->sqScaleOff);
	const float *norm = (const float *) (tier3_dram_base + tier3_shared->normOff);
	const uint8 *sq = (const uint8 *) (tier3_cxl_base + tier3_shared->sqOff);
	float	   *t = palloc(sizeof(float) * dim);
	int8	   *T8 = palloc0(dim + 64);
	int32	   *dots = palloc(sizeof(int32) * Max(ncands, 1));
	double		amax = 0;
	float		st;
	bool		useVnni = false;

	for (int d = 0; d < dim; d++)
	{
		float		qn = (q[d] - sqMin[d]) / sqScale[d];

		t[d] = 2.0f * sqScale[d] * sqScale[d] * qn;
		amax = Max(amax, fabs((double) t[d]));
	}
	st = amax > 0 ? (float) (amax / 127.0) : 1.0f;
	for (int d = 0; d < dim; d++)
		T8[d] = (int8) lrintf(t[d] / st);

#if defined(__x86_64__)
	useVnni = !tier3_cxl_scalar_access && __builtin_cpu_supports("avx512vnni") &&
		__builtin_cpu_supports("avx512bw");
	if (useVnni)
		SqDotVnni(sq, dim, T8, cands, ncands, dots);
#endif
	if (!useVnni)
	{
		for (int i = 0; i < ncands; i++)
		{
			const volatile uint8 *c = sq + cands[i].idx * dim;
			int32		s = 0;

			for (int d = 0; d < dim; d++)
				s += (int32) T8[d] * (int32) c[d];
			dots[i] = s;
		}
	}
	for (int i = 0; i < ncands; i++)
		cands[i].dist = norm[cands[i].idx] - st * (float) dots[i];

	pfree(t);
	pfree(T8);
	pfree(dots);
}

/*
 * Keep the beta smallest of cands[0..n) at the front, sorted; returns beta
 */
static int
SelectTopBeta(Tier3Candidate * cands, int n, int beta)
{
	if (beta >= n)
	{
		qsort(cands, n, sizeof(Tier3Candidate), CompareCandidates);
		return n;
	}
	for (int i = beta / 2 - 1; i >= 0; i--)
		HeapSiftDown(cands, beta, i);
	for (int i = beta; i < n; i++)
	{
		if (cands[i].dist < cands[0].dist)
		{
			cands[0] = cands[i];
			HeapSiftDown(cands, beta, 0);
		}
	}
	qsort(cands, beta, sizeof(Tier3Candidate), CompareCandidates);
	return beta;
}

/*
 * Stage 2 on the MUs: the top beta candidates, sorted, replace cands[]
 */
static int
MuStage(const float *q, Tier3Candidate * cands, int ncands, int beta)
{
#ifdef TIER3_MU
	const float *sqMin = (const float *) (tier3_dram_base + tier3_shared->sqMinOff);
	const float *sqScale = (const float *) (tier3_dram_base + tier3_shared->sqScaleOff);
	const uint8 *sq = (const uint8 *) (tier3_cxl_base + tier3_shared->sqOff);
	uint64		key = tier3_shared->buildId ^ ((uint64) tier3_shared->changeCount << 48) ^
		((uint64) tier3_shared->relid << 32);
	Tier3Candidate *out = palloc(sizeof(Tier3Candidate) * Max(beta, 1));
	Tier3MuConfig cfg;
	Tier3MuTimes times;
	char		notice[512];
	char		err[256];
	int			nout;

	cfg.mode = tier3_offload;
	cfg.kernelPath = tier3_mu_kernel;
	cfg.tasks = tier3_mu_tasks;
	cfg.batch = tier3_mu_batch;
	cfg.subs = tier3_mu_subs;
	cfg.spread = tier3_mu_locality;
	cfg.registerStatic = tier3_mu_register_static ? 1 : 0;
	cfg.profDir = tier3_mu_profile_dir;
	cfg.group = tier3_mu_group;
	memset(&times, 0, sizeof(times));

	nout = Tier3MuRefine(&cfg, key, sq, tier3_shared->n, tier3_shared->dim, sqMin, sqScale, q,
						 cands, ncands, beta, out, &times, notice, sizeof(notice), err, sizeof(err));
	if (notice[0])
		elog(LOG, "%s", notice);
	if (nout < 0)
		ereport(ERROR,
				(errcode(ERRCODE_EXTERNAL_ROUTINE_EXCEPTION),
				 errmsg("tier3 MU offload failed: %s", err)));
	memcpy(cands, out, sizeof(Tier3Candidate) * nout);
	pfree(out);

	stat_mu_queries++;
	stat_mu_prep_us += times.prepUs;
	stat_mu_refine_us += times.refineUs;
	stat_mu_merge_us += times.mergeUs;
	stat_mu_read_us += times.readUs;
	elog(DEBUG1, "tier3 MU %s: prep %.1f us, refine %.1f us, merge %.1f us, read %.1f us",
		 tier3_offload == TIER3_OFFLOAD_PAR ? "par" : tier3_offload == TIER3_OFFLOAD_SWAR ? "swar" :
		 tier3_offload == TIER3_OFFLOAD_SWAR_PF ? "swar_pf" :
		 tier3_offload == TIER3_OFFLOAD_VPE ? "vpe" : tier3_offload == TIER3_OFFLOAD_SWAR_TM ? "swar_tm" : "par_tm",
		 times.prepUs, times.refineUs, times.mergeUs, times.readUs);
	return nout;
#else
	elog(ERROR, "this build of vector has no MU offload");
	return 0;
#endif
}

/*
 * Run stages 1 and 2, leaving the top beta TIDs in so->results
 */
static void
Search(IndexScanDesc scan, Vector * query)
{
	Tier3ScanOpaque so = (Tier3ScanOpaque) scan->opaque;
	Tier3Candidate *cands;
	int			alpha;
	int			beta;
	int			ncands;
	const ItemPointerData *tids;
	instr_time	t0,
				t1,
				t2;

	/* Returns holding the tier3 lock in share mode */
	Tier3EnsureLoaded(scan->indexRelation);

	if (query->dim != tier3_shared->dim)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("expected %d dimensions, not %d", tier3_shared->dim, query->dim)));

	if (tier3_shared->n == 0)
	{
		LWLockRelease(tier3_shared->lock);
		return;
	}

	alpha = (int) Min((int64) tier3_alpha, tier3_shared->n);
	beta = Min(tier3_beta, alpha);
	cands = palloc(sizeof(Tier3Candidate) * alpha);

	INSTR_TIME_SET_CURRENT(t0);
	ncands = PqStage(query->x, alpha, cands);
	INSTR_TIME_SET_CURRENT(t1);
	if (tier3_stage2_marker)
		(void) syscall(5000);
	if (tier3_offload == TIER3_OFFLOAD_OFF)
	{
		if (tier3_cpu_kernel == TIER3_CPU_VNNI && tier3_shared->normOff > 0)
			SqRefineInt8(query->x, cands, ncands);
		else
			SqRefine(query->x, cands, ncands);
		if (tier3_cpu_topk)
			ncands = SelectTopBeta(cands, ncands, beta);
		else
			qsort(cands, ncands, sizeof(Tier3Candidate), CompareCandidates);
	}
	else
		ncands = MuStage(query->x, cands, ncands, beta);
	if (tier3_stage2_marker)
		(void) syscall(5001);
	INSTR_TIME_SET_CURRENT(t2);

	tids = (const ItemPointerData *) (tier3_dram_base + tier3_shared->tidsOff);
	so->nresults = Min(beta, ncands);
	so->results = palloc(sizeof(ItemPointerData) * so->nresults);
	for (int i = 0; i < so->nresults; i++)
		so->results[i] = tids[cands[i].idx];

	LWLockRelease(tier3_shared->lock);

	INSTR_TIME_SUBTRACT(t2, t1);
	INSTR_TIME_SUBTRACT(t1, t0);
	stat_queries++;
	stat_pq_ms += INSTR_TIME_GET_MILLISEC(t1);
	stat_sq_ms += INSTR_TIME_GET_MILLISEC(t2);

	pfree(cands);
}

/*
 * Prepare for an index scan
 */
IndexScanDesc
tier3beginscan(Relation index, int nkeys, int norderbys)
{
	IndexScanDesc scan = RelationGetIndexScan(index, nkeys, norderbys);
	Tier3ScanOpaque so = (Tier3ScanOpaque) palloc0(sizeof(Tier3ScanOpaqueData));

	so->first = true;
	so->tmpCtx = AllocSetContextCreate(CurrentMemoryContext, "Tier3 scan temporary context", ALLOCSET_DEFAULT_SIZES);

	scan->xs_orderbyvals = palloc0(sizeof(Datum) * Max(norderbys, 1));
	scan->xs_orderbynulls = palloc0(sizeof(bool) * Max(norderbys, 1));
	scan->opaque = so;
	return scan;
}

/*
 * Start or restart an index scan
 */
void
tier3rescan(IndexScanDesc scan, ScanKey keys, int nkeys, ScanKey orderbys, int norderbys)
{
	Tier3ScanOpaque so = (Tier3ScanOpaque) scan->opaque;

	if (keys && scan->numberOfKeys > 0)
		memmove(scan->keyData, keys, scan->numberOfKeys * sizeof(ScanKeyData));

	if (orderbys && scan->numberOfOrderBys > 0)
		memmove(scan->orderByData, orderbys, scan->numberOfOrderBys * sizeof(ScanKeyData));

	MemoryContextReset(so->tmpCtx);
	so->results = NULL;
	so->nresults = 0;
	so->pos = 0;
	so->first = true;
}

/*
 * Fetch the next tuple in the given scan
 *
 * The ORDER BY value returned is 0, a lower bound of every exact distance,
 * so the executor's reorder queue collects all beta tuples, fetches them
 * from the heap and returns them by exact distance (stage 3).
 */
bool
tier3gettuple(IndexScanDesc scan, ScanDirection dir)
{
	Tier3ScanOpaque so = (Tier3ScanOpaque) scan->opaque;

	Assert(ScanDirectionIsForward(dir));

	if (so->first)
	{
		MemoryContext oldCtx;

		pgstat_count_index_scan(scan->indexRelation);
		if (scan->instrument)
			scan->instrument->nsearches++;

		if (scan->orderByData == NULL)
			elog(ERROR, "cannot scan tier3 index without order");

		if (!IsMVCCSnapshot(scan->xs_snapshot))
			elog(ERROR, "non-MVCC snapshots are not supported with tier3");

		so->first = false;

		/* ORDER BY NULL: nothing to rank */
		if (scan->orderByData->sk_flags & SK_ISNULL)
			return false;

		oldCtx = MemoryContextSwitchTo(so->tmpCtx);
		Search(scan, DatumGetVector(scan->orderByData->sk_argument));
		MemoryContextSwitchTo(oldCtx);
	}

	if (so->pos >= so->nresults)
		return false;

	scan->xs_heaptid = so->results[so->pos++];
	scan->xs_recheck = false;
	scan->xs_recheckorderby = true;
	scan->xs_orderbyvals[0] = Float8GetDatum(0.0);
	scan->xs_orderbynulls[0] = false;
	return true;
}

/*
 * End a scan and release resources
 */
void
tier3endscan(IndexScanDesc scan)
{
	Tier3ScanOpaque so = (Tier3ScanOpaque) scan->opaque;

	MemoryContextDelete(so->tmpCtx);
	pfree(so);
	scan->opaque = NULL;
}

/*
 * Per-backend average stage timings (stage 3 happens in the executor)
 */
FUNCTION_PREFIX PG_FUNCTION_INFO_V1(tier3_stats);
Datum
tier3_stats(PG_FUNCTION_ARGS)
{
	bool		reset = PG_GETARG_BOOL(0);
	char	   *res;

	if (stat_queries == 0)
		res = psprintf("queries=0");
	else
		res = psprintf("queries=" INT64_FORMAT " stage1_pq_dram_ms=%.4f stage2_sq_cxl_ms=%.4f",
					   stat_queries, stat_pq_ms / stat_queries, stat_sq_ms / stat_queries);
	if (stat_mu_queries > 0)
		res = psprintf("%s mu_queries=" INT64_FORMAT " mu_prep_us=%.1f mu_refine_us=%.1f mu_merge_us=%.1f mu_read_us=%.1f",
					   res, stat_mu_queries, stat_mu_prep_us / stat_mu_queries,
					   stat_mu_refine_us / stat_mu_queries, stat_mu_merge_us / stat_mu_queries,
					   stat_mu_read_us / stat_mu_queries);

	if (reset)
	{
		stat_queries = 0;
		stat_pq_ms = 0;
		stat_sq_ms = 0;
		stat_mu_queries = 0;
		stat_mu_prep_us = 0;
		stat_mu_refine_us = 0;
		stat_mu_merge_us = 0;
		stat_mu_read_us = 0;
	}

	PG_RETURN_TEXT_P(cstring_to_text(res));
}
