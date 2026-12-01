#include "postgres.h"

#include <float.h>
#include <math.h>
#include <time.h>

#include "access/generic_xlog.h"
#include "access/tableam.h"
#include "access/xloginsert.h"
#include "catalog/index.h"
#include "common/pg_prng.h"
#include "miscadmin.h"
#include "storage/bufmgr.h"
#include "tier3.h"
#include "commands/vacuum.h"
#include "utils/memutils.h"
#include "utils/timestamp.h"
#include "utils/rel.h"
#include "vector.h"

typedef struct Tier3BuildState
{
	Relation	heap;
	Relation	index;
	int			dim;
	int			m;
	int			subdim;

	/* Pass 1: reservoir sample for training */
	float	   *samples;
	int			nsamples;
	double		seen;

	/* Trained parameters, blob layout (see tier3.h) */
	float	   *blob;
	float	   *codebook;
	float	   *sqMin;
	float	   *sqScale;

	/* IVF coarse quantizer: nlists x dim centroids (0 lists = no IVF) */
	int			nlists;
	float	   *centroids;

	/* Pass 2: encoded tuples (and raw vectors for the graph) kept in memory */
	bool		graph;
	int64		n;
	int64		cap;
	ItemPointerData *tids;
	uint8	   *codes;			/* n x (m + dim) */
	float	   *vecs;			/* n x dim, graph builds only */
	int32	   *listOf;			/* n, IVF builds only */

	MemoryContext tmpCtx;
}			Tier3BuildState;

static void
InitPage(Buffer buf, Page page)
{
	PageInit(page, BufferGetPageSize(buf), sizeof(Tier3PageOpaqueData));
	Tier3PageGetOpaque(page)->page_id = TIER3_PAGE_ID;
}

static Buffer
NewBuffer(Relation index, ForkNumber forkNum)
{
	Buffer		buf = ReadBufferExtended(index, forkNum, P_NEW, RBM_NORMAL, NULL);

	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	return buf;
}

static void
SetMetaLower(Page page, Tier3MetaPage meta)
{
	((PageHeader) page)->pd_lower = ((char *) meta + sizeof(Tier3MetaPageData)) - (char *) page;
}

/*
 * Write an untrained metapage (empty table or init fork)
 */
static void
WriteEmptyMetaPage(Relation index, ForkNumber forkNum, int dim, int m)
{
	Buffer		buf = NewBuffer(index, forkNum);
	Page		page = BufferGetPage(buf);
	Tier3MetaPage meta;

	InitPage(buf, page);
	meta = Tier3PageGetMeta(page);
	MemSet(meta, 0, sizeof(Tier3MetaPageData));
	meta->magicNumber = TIER3_MAGIC_NUMBER;
	meta->version = TIER3_VERSION;
	meta->dim = dim;
	meta->m = m;
	meta->buildId = (uint64) GetCurrentTimestamp();
	meta->trained = false;
	meta->blobStart = TIER3_METAPAGE_BLKNO + 1;
	meta->dataStart = TIER3_METAPAGE_BLKNO + 1;
	SetMetaLower(page, meta);

	MarkBufferDirty(buf);
	UnlockReleaseBuffer(buf);
}

static int
GetIndexDimensions(Relation index)
{
	return TupleDescAttr(index->rd_att, 0)->atttypmod;
}

static void
CheckDimensions(Tier3BuildState * bs, int dim)
{
	if (bs->dim < 0)
	{
		if (dim > TIER3_MAX_DIM)
			ereport(ERROR,
					(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("column cannot have more than %d dimensions for tier3 index", TIER3_MAX_DIM)));
		if (dim % bs->m != 0)
			ereport(ERROR,
					(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
					 errmsg("dimensions (%d) must be divisible by m (%d)", dim, bs->m)));
		bs->dim = dim;
		bs->subdim = dim / bs->m;
	}
	else if (dim != bs->dim)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("expected %d dimensions, not %d", bs->dim, dim)));
}

/*
 * Pass 1 callback: reservoir sample
 */
static void
SampleCallback(Relation index, ItemPointer tid, Datum *values,
			   bool *isnull, bool tupleIsAlive, void *state)
{
	Tier3BuildState *bs = (Tier3BuildState *) state;
	MemoryContext oldCtx;
	Vector	   *vec;
	int			slot = -1;

	if (isnull[0])
		return;

	oldCtx = MemoryContextSwitchTo(bs->tmpCtx);
	vec = DatumGetVector(values[0]);
	CheckDimensions(bs, vec->dim);
	MemoryContextSwitchTo(oldCtx);

	if (bs->samples == NULL)
		bs->samples = palloc_extended((Size) TIER3_MAX_SAMPLES * bs->dim * sizeof(float), MCXT_ALLOC_HUGE);

	if (bs->nsamples < TIER3_MAX_SAMPLES)
		slot = bs->nsamples++;
	else
	{
		int64		j = (int64) (pg_prng_double(&pg_global_prng_state) * (bs->seen + 1));

		if (j < TIER3_MAX_SAMPLES)
			slot = (int) j;
	}
	bs->seen += 1;

	if (slot >= 0)
		memcpy(bs->samples + (Size) slot * bs->dim, vec->x, bs->dim * sizeof(float));

	MemoryContextReset(bs->tmpCtx);
}

static inline float
SubL2(const float *a, const float *b, int len)
{
	float		d = 0;

	for (int i = 0; i < len; i++)
	{
		float		diff = a[i] - b[i];

		d += diff * diff;
	}
	return d;
}

static inline int
NearestCentroid(const float *sub, const float *cent, int subdim)
{
	int			best = 0;
	float		bestd = FLT_MAX;

	for (int c = 0; c < TIER3_KSUB; c++)
	{
		float		d = SubL2(sub, cent + c * subdim, subdim);

		if (d < bestd)
		{
			bestd = d;
			best = c;
		}
	}
	return best;
}

/*
 * Train the PQ codebook (k-means per subspace) and SQ params (per-dim min/max)
 */
static void
Train(Tier3BuildState * bs)
{
	int			ns = bs->nsamples;
	int			dim = bs->dim;
	int			subdim = bs->subdim;
	int		   *assign = palloc(sizeof(int) * ns);
	float	   *sum = palloc(sizeof(float) * TIER3_KSUB * subdim);
	int		   *cnt = palloc(sizeof(int) * TIER3_KSUB);

	bs->blob = palloc0(TIER3_BLOB_FLOATS(bs->m, dim) * sizeof(float));
	bs->codebook = bs->blob;
	bs->sqMin = bs->codebook + (Size) bs->m * TIER3_KSUB * subdim;
	bs->sqScale = bs->sqMin + dim;

	for (int s = 0; s < bs->m; s++)
	{
		float	   *cent = bs->codebook + (Size) s * TIER3_KSUB * subdim;

		/* Init from evenly strided samples */
		for (int c = 0; c < TIER3_KSUB; c++)
		{
			int			idx = (int) ((int64) c * ns / TIER3_KSUB);

			memcpy(cent + c * subdim, bs->samples + (Size) idx * dim + s * subdim, subdim * sizeof(float));
		}

		for (int it = 0; it < TIER3_KMEANS_ITERS; it++)
		{
			CHECK_FOR_INTERRUPTS();

			for (int i = 0; i < ns; i++)
				assign[i] = NearestCentroid(bs->samples + (Size) i * dim + s * subdim, cent, subdim);

			MemSet(sum, 0, sizeof(float) * TIER3_KSUB * subdim);
			MemSet(cnt, 0, sizeof(int) * TIER3_KSUB);
			for (int i = 0; i < ns; i++)
			{
				const float *v = bs->samples + (Size) i * dim + s * subdim;

				cnt[assign[i]]++;
				for (int d = 0; d < subdim; d++)
					sum[assign[i] * subdim + d] += v[d];
			}

			/* Empty clusters keep their previous centroid */
			for (int c = 0; c < TIER3_KSUB; c++)
			{
				if (cnt[c] == 0)
					continue;
				for (int d = 0; d < subdim; d++)
					cent[c * subdim + d] = sum[c * subdim + d] / cnt[c];
			}
		}
	}

	for (int d = 0; d < dim; d++)
	{
		float		lo = FLT_MAX;
		float		hi = -FLT_MAX;

		for (int i = 0; i < ns; i++)
		{
			float		x = bs->samples[(Size) i * dim + d];

			lo = Min(lo, x);
			hi = Max(hi, x);
		}
		bs->sqMin[d] = lo;
		bs->sqScale[d] = hi > lo ? (hi - lo) / 255.0f : 1.0f;
	}

	pfree(assign);
	pfree(sum);
	pfree(cnt);
}

static int
NearestList(const float *x, const float *centroids, int nlists, int dim)
{
	int			best = 0;
	float		bestd = FLT_MAX;

	for (int c = 0; c < nlists; c++)
	{
		float		d = SubL2(x, centroids + (Size) c * dim, dim);

		if (d < bestd)
		{
			bestd = d;
			best = c;
		}
	}
	return best;
}

/*
 * Train the IVF coarse quantizer (k-means over the full vectors)
 */
static void
TrainIvf(Tier3BuildState * bs, int lists)
{
	int			ns = bs->nsamples;
	int			dim = bs->dim;
	int		   *assign = palloc(sizeof(int) * ns);
	double	   *sum = palloc_extended(sizeof(double) * lists * dim, MCXT_ALLOC_HUGE);
	int		   *cnt = palloc(sizeof(int) * lists);

	bs->nlists = Min(lists, ns);
	bs->centroids = palloc_extended(sizeof(float) * bs->nlists * dim, MCXT_ALLOC_HUGE);

	/* Init from evenly strided samples */
	for (int c = 0; c < bs->nlists; c++)
	{
		int			idx = (int) ((int64) c * ns / bs->nlists);

		memcpy(bs->centroids + (Size) c * dim, bs->samples + (Size) idx * dim, dim * sizeof(float));
	}

	for (int it = 0; it < TIER3_KMEANS_ITERS; it++)
	{
		for (int i = 0; i < ns; i++)
		{
			if (i % 256 == 0)
				CHECK_FOR_INTERRUPTS();
			assign[i] = NearestList(bs->samples + (Size) i * dim, bs->centroids, bs->nlists, dim);
		}

		MemSet(sum, 0, sizeof(double) * bs->nlists * dim);
		MemSet(cnt, 0, sizeof(int) * bs->nlists);
		for (int i = 0; i < ns; i++)
		{
			const float *v = bs->samples + (Size) i * dim;
			double	   *acc = sum + (Size) assign[i] * dim;

			cnt[assign[i]]++;
			for (int d = 0; d < dim; d++)
				acc[d] += v[d];
		}

		/* Empty lists keep their previous centroid */
		for (int c = 0; c < bs->nlists; c++)
		{
			if (cnt[c] == 0)
				continue;
			for (int d = 0; d < dim; d++)
				bs->centroids[(Size) c * dim + d] = sum[(Size) c * dim + d] / cnt[c];
		}
	}

	pfree(assign);
	pfree(sum);
	pfree(cnt);
}

/*
 * Reorder the encoded tuples by list (counting sort) and build the IVF blob
 */
static char *
SortByList(Tier3BuildState * bs, Size *bytes)
{
	Size		codeLen = bs->m + bs->dim;
	Tier3IvfHeader hdr;
	char	   *blob;
	int64	   *offsets;
	int64	   *next;
	ItemPointerData *tids;
	uint8	   *codes;

	hdr.nlists = bs->nlists;
	hdr.dim = bs->dim;
	hdr.n = bs->n;
	*bytes = TIER3_IVF_BYTES(&hdr);
	blob = palloc_extended(*bytes, MCXT_ALLOC_HUGE | MCXT_ALLOC_ZERO);
	memcpy(blob, &hdr, sizeof(hdr));
	memcpy(blob + TIER3_IVF_CENTROIDS_OFF, bs->centroids, sizeof(float) * bs->nlists * bs->dim);
	offsets = (int64 *) (blob + TIER3_IVF_OFFSETS_OFF(&hdr));

	for (int64 i = 0; i < bs->n; i++)
		offsets[bs->listOf[i] + 1]++;
	for (int c = 0; c < bs->nlists; c++)
		offsets[c + 1] += offsets[c];

	next = palloc(sizeof(int64) * bs->nlists);
	memcpy(next, offsets, sizeof(int64) * bs->nlists);
	tids = palloc_extended(sizeof(ItemPointerData) * Max(bs->n, 1), MCXT_ALLOC_HUGE);
	codes = palloc_extended(codeLen * Max(bs->n, 1), MCXT_ALLOC_HUGE);
	for (int64 i = 0; i < bs->n; i++)
	{
		int64		j = next[bs->listOf[i]]++;

		tids[j] = bs->tids[i];
		memcpy(codes + j * codeLen, bs->codes + i * codeLen, codeLen);
	}

	pfree(next);
	pfree(bs->tids);
	pfree(bs->codes);
	bs->tids = tids;
	bs->codes = codes;
	return blob;
}

/*
 * Encode a vector: m PQ bytes followed by dim SQ bytes
 */
static void
Encode(const float *x, int dim, int m, const float *codebook,
	   const float *sqMin, const float *sqScale, uint8 *codes)
{
	int			subdim = dim / m;

	for (int s = 0; s < m; s++)
		codes[s] = (uint8) NearestCentroid(x + s * subdim, codebook + (Size) s * TIER3_KSUB * subdim, subdim);

	for (int d = 0; d < dim; d++)
	{
		float		q = rintf((x[d] - sqMin[d]) / sqScale[d]);

		codes[m + d] = (uint8) Min(Max(q, 0.0f), 255.0f);
	}
}

/*
 * Pass 2 callback: encode into memory
 */
static void
EncodeCallback(Relation index, ItemPointer tid, Datum *values,
			   bool *isnull, bool tupleIsAlive, void *state)
{
	Tier3BuildState *bs = (Tier3BuildState *) state;
	MemoryContext oldCtx;
	Vector	   *vec;
	Size		codeLen = bs->m + bs->dim;

	if (isnull[0])
		return;

	if (bs->n == bs->cap)
	{
		bs->cap = Max(bs->cap * 2, 1024);
		bs->tids = repalloc_huge(bs->tids, sizeof(ItemPointerData) * bs->cap);
		bs->codes = repalloc_huge(bs->codes, codeLen * bs->cap);
		if (bs->graph)
			bs->vecs = repalloc_huge(bs->vecs, sizeof(float) * bs->dim * bs->cap);
		if (bs->nlists > 0)
			bs->listOf = repalloc_huge(bs->listOf, sizeof(int32) * bs->cap);
	}

	oldCtx = MemoryContextSwitchTo(bs->tmpCtx);
	vec = DatumGetVector(values[0]);
	CheckDimensions(bs, vec->dim);

	bs->tids[bs->n] = *tid;
	Encode(vec->x, bs->dim, bs->m, bs->codebook, bs->sqMin, bs->sqScale, bs->codes + bs->n * codeLen);
	if (bs->graph)
		memcpy(bs->vecs + bs->n * bs->dim, vec->x, sizeof(float) * bs->dim);
	if (bs->nlists > 0)
		bs->listOf[bs->n] = NearestList(vec->x, bs->centroids, bs->nlists, bs->dim);
	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(bs->tmpCtx);

	bs->n++;
}

/*
 * Write the encoded tuples to data pages, in node id order
 */
static BlockNumber
WriteDataPages(Tier3BuildState * bs)
{
	Size		codeLen = bs->m + bs->dim;
	Size		itupSize = TIER3_TUPLE_SIZE(bs->m, bs->dim);
	Tier3Tuple	itup = palloc0(itupSize);
	Buffer		buf = NewBuffer(bs->index, MAIN_FORKNUM);
	Page		page = BufferGetPage(buf);
	BlockNumber start = BufferGetBlockNumber(buf);

	InitPage(buf, page);
	for (int64 i = 0; i < bs->n; i++)
	{
		itup->heaptid = bs->tids[i];
		memcpy(itup->codes, bs->codes + i * codeLen, codeLen);

		if (PageGetFreeSpace(page) < MAXALIGN(itupSize))
		{
			MarkBufferDirty(buf);
			UnlockReleaseBuffer(buf);
			buf = NewBuffer(bs->index, MAIN_FORKNUM);
			page = BufferGetPage(buf);
			InitPage(buf, page);
		}

		if (PageAddItem(page, (Item) itup, itupSize, InvalidOffsetNumber, false, false) == InvalidOffsetNumber)
			elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(bs->index));
	}
	MarkBufferDirty(buf);
	UnlockReleaseBuffer(buf);

	pfree(itup);
	return start;
}

/*
 * Write the codebook + SQ params blob, one item per page
 */
static BlockNumber
WriteBlob(Relation index, const void *blob, Size bytes)
{
	BlockNumber start = InvalidBlockNumber;
	Size		done = 0;

	while (done < bytes)
	{
		Buffer		buf = NewBuffer(index, MAIN_FORKNUM);
		Page		page = BufferGetPage(buf);
		Size		chunk = Min(bytes - done, TIER3_BLOB_CHUNK);

		if (start == InvalidBlockNumber)
			start = BufferGetBlockNumber(buf);

		InitPage(buf, page);
		if (PageAddItem(page, (Item) ((const char *) blob + done), chunk, InvalidOffsetNumber, false, false) == InvalidOffsetNumber)
			elog(ERROR, "failed to add codebook item to \"%s\"", RelationGetRelationName(index));
		done += chunk;

		MarkBufferDirty(buf);
		UnlockReleaseBuffer(buf);
	}

	return start;
}

/*
 * Build the index: flat, with the HNSW graph, or with the IVF lists
 */
static IndexBuildResult *
BuildIndex(Relation heap, Relation index, IndexInfo *indexInfo, Tier3Kind kind)
{
	bool		graph = kind == TIER3_KIND_HNSW;
	IndexBuildResult *result;
	Tier3BuildState bs;
	Buffer		metabuf;
	Page		metapage;
	Tier3MetaPage meta;
	BlockNumber blobStart;
	Size		blobBytes;
	BlockNumber graphStart = InvalidBlockNumber;
	Size		graphBytes = 0;
	BlockNumber ivfStart = InvalidBlockNumber;
	Size		ivfBytes = 0;
	char	   *ivfBlob = NULL;
	BlockNumber dataStart;

	if (RelationGetNumberOfBlocks(index) != 0)
		elog(ERROR, "index \"%s\" already contains data", RelationGetRelationName(index));

	MemSet(&bs, 0, sizeof(bs));
	bs.heap = heap;
	bs.index = index;
	bs.m = Tier3GetM(index);
	bs.dim = -1;
	bs.graph = graph;
	bs.tmpCtx = AllocSetContextCreate(CurrentMemoryContext, "Tier3 build temporary context", ALLOCSET_DEFAULT_SIZES);

	if (GetIndexDimensions(index) > 0)
		CheckDimensions(&bs, GetIndexDimensions(index));

	/* Pass 1: sample */
	table_index_build_scan(heap, index, indexInfo, true, true, SampleCallback, (void *) &bs, NULL);

	if (bs.nsamples == 0)
	{
		WriteEmptyMetaPage(index, MAIN_FORKNUM, bs.dim, bs.m);
		goto done;
	}

	if (graph)
	{
		/* Raw vectors + layer 0 lists dominate */
		Size		need = (Size) bs.seen * (bs.dim * sizeof(float) + 2 * Tier3GetGraphM(index) * sizeof(int32) * 1.1);

		if (need > (Size) maintenance_work_mem * 1024)
			ereport(ERROR,
					(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("tier3hnsw build needs %zu MB, maintenance_work_mem is %d MB",
							need / (1024 * 1024) + 1, maintenance_work_mem / 1024)));
	}

	Train(&bs);
	if (kind == TIER3_KIND_IVF)
		TrainIvf(&bs, Tier3GetLists(index));
	pfree(bs.samples);
	bs.samples = NULL;

	/* Pass 2: encode (and keep raw vectors for the graph) */
	bs.cap = Max((int64) bs.seen, 1024);
	bs.tids = palloc_extended(sizeof(ItemPointerData) * bs.cap, MCXT_ALLOC_HUGE);
	bs.codes = palloc_extended((Size) (bs.m + bs.dim) * bs.cap, MCXT_ALLOC_HUGE);
	if (graph)
		bs.vecs = palloc_extended(sizeof(float) * bs.dim * bs.cap, MCXT_ALLOC_HUGE);
	if (bs.nlists > 0)
		bs.listOf = palloc_extended(sizeof(int32) * bs.cap, MCXT_ALLOC_HUGE);
	table_index_build_scan(heap, index, indexInfo, true, true, EncodeCallback, (void *) &bs, NULL);

	if (bs.nlists > 0)
		ivfBlob = SortByList(&bs, &ivfBytes);

	/* Layout: metapage, codebook blob, graph or IVF blob, data pages (appendable tail) */
	metabuf = NewBuffer(index, MAIN_FORKNUM);
	Assert(BufferGetBlockNumber(metabuf) == TIER3_METAPAGE_BLKNO);
	metapage = BufferGetPage(metabuf);
	InitPage(metabuf, metapage);

	blobBytes = TIER3_BLOB_FLOATS(bs.m, bs.dim) * sizeof(float);
	blobStart = WriteBlob(index, bs.blob, blobBytes);

	if (graph)
	{
		char	   *graphBlob = Tier3BuildGraph(bs.vecs, bs.n, bs.dim, Tier3GetGraphM(index),
												Tier3GetEfConstruction(index), &graphBytes);

		pfree(bs.vecs);
		bs.vecs = NULL;
		graphStart = WriteBlob(index, graphBlob, graphBytes);
		pfree(graphBlob);
	}

	if (ivfBlob != NULL)
	{
		ivfStart = WriteBlob(index, ivfBlob, ivfBytes);
		pfree(ivfBlob);
	}

	dataStart = WriteDataPages(&bs);

	meta = Tier3PageGetMeta(metapage);
	MemSet(meta, 0, sizeof(Tier3MetaPageData));
	meta->magicNumber = TIER3_MAGIC_NUMBER;
	meta->version = TIER3_VERSION;
	meta->dim = bs.dim;
	meta->m = bs.m;
	meta->n = bs.n;
	meta->buildId = (uint64) GetCurrentTimestamp();
	meta->changeCount = 0;
	meta->trained = true;
	meta->blobStart = blobStart;
	meta->blobBytes = blobBytes;
	meta->dataStart = dataStart;
	meta->hasGraph = graph;
	meta->graphStart = graphStart;
	meta->graphBytes = graphBytes;
	meta->nlists = bs.nlists;
	meta->ivfStart = ivfStart;
	meta->ivfBytes = ivfBytes;
	SetMetaLower(metapage, meta);
	MarkBufferDirty(metabuf);
	UnlockReleaseBuffer(metabuf);

done:
	if (RelationNeedsWAL(index))
		log_newpage_range(index, MAIN_FORKNUM, 0, RelationGetNumberOfBlocks(index), true);

	MemoryContextDelete(bs.tmpCtx);

	result = (IndexBuildResult *) palloc(sizeof(IndexBuildResult));
	result->heap_tuples = bs.seen;
	result->index_tuples = bs.n;
	return result;
}

IndexBuildResult *
tier3build(Relation heap, Relation index, IndexInfo *indexInfo)
{
	return BuildIndex(heap, index, indexInfo, TIER3_KIND_FLAT);
}

IndexBuildResult *
tier3hnswbuild(Relation heap, Relation index, IndexInfo *indexInfo)
{
	return BuildIndex(heap, index, indexInfo, TIER3_KIND_HNSW);
}

IndexBuildResult *
tier3ivfbuild(Relation heap, Relation index, IndexInfo *indexInfo)
{
	return BuildIndex(heap, index, indexInfo, TIER3_KIND_IVF);
}

/*
 * Build the index for an unlogged table
 */
void
tier3buildempty(Relation index)
{
	int			dim = GetIndexDimensions(index);

	WriteEmptyMetaPage(index, INIT_FORKNUM, dim, Tier3GetM(index));
	log_newpage_range(index, INIT_FORKNUM, 0, RelationGetNumberOfBlocksInFork(index, INIT_FORKNUM), true);
}

/*
 * Read the codebook + SQ params blob
 */
static float *
ReadBlob(Relation index, Tier3MetaPage meta)
{
	float	   *blob = palloc(meta->blobBytes);
	Size		done = 0;

	for (BlockNumber blkno = meta->blobStart; done < meta->blobBytes; blkno++)
	{
		Buffer		buf = ReadBuffer(index, blkno);
		Page		page;
		ItemId		itemid;

		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		itemid = PageGetItemId(page, FirstOffsetNumber);
		memcpy((char *) blob + done, PageGetItem(page, itemid), ItemIdGetLength(itemid));
		done += ItemIdGetLength(itemid);
		UnlockReleaseBuffer(buf);
	}

	return blob;
}

/*
 * Insert a tuple into the index
 *
 * Appends to the last data page and bumps the metapage change counter, so
 * the next scan reloads the DRAM/CXL regions. Fine for a research index
 * that is bulk-built; not meant for insert-heavy workloads.
 */
bool
tier3insert(Relation index, Datum *values, bool *isnull, ItemPointer heap_tid,
			Relation heap, IndexUniqueCheck checkUnique, bool indexUnchanged,
			IndexInfo *indexInfo)
{
	MemoryContext oldCtx;
	MemoryContext insertCtx;
	Buffer		metabuf;
	Tier3MetaPageData metaCopy;
	Vector	   *vec;
	float	   *blob;
	Tier3Tuple	itup;
	Size		itupSize;
	BlockNumber nblocks;
	Buffer		buf = InvalidBuffer;
	GenericXLogState *state;
	Page		page;
	Tier3MetaPage meta;
	bool		newPage = false;

	if (isnull[0])
		return false;

	insertCtx = AllocSetContextCreate(CurrentMemoryContext, "Tier3 insert temporary context", ALLOCSET_DEFAULT_SIZES);
	oldCtx = MemoryContextSwitchTo(insertCtx);

	vec = DatumGetVector(values[0]);

	/* Serializes inserts, vacuum and region loads */
	metabuf = ReadBuffer(index, TIER3_METAPAGE_BLKNO);
	LockBuffer(metabuf, BUFFER_LOCK_EXCLUSIVE);
	metaCopy = *Tier3PageGetMeta(BufferGetPage(metabuf));

	if (!metaCopy.trained)
		ereport(ERROR,
				(errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
				 errmsg("tier3 index \"%s\" was built on an empty table", RelationGetRelationName(index)),
				 errhint("REINDEX after loading data.")));
	if (vec->dim != metaCopy.dim)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("expected %d dimensions, not %d", metaCopy.dim, vec->dim)));

	blob = ReadBlob(index, &metaCopy);
	itupSize = TIER3_TUPLE_SIZE(metaCopy.m, metaCopy.dim);
	itup = palloc0(itupSize);
	itup->heaptid = *heap_tid;
	Encode(vec->x, metaCopy.dim, metaCopy.m, blob,
		   blob + (Size) metaCopy.m * TIER3_KSUB * (metaCopy.dim / metaCopy.m),
		   blob + (Size) metaCopy.m * TIER3_KSUB * (metaCopy.dim / metaCopy.m) + metaCopy.dim,
		   itup->codes);

	nblocks = RelationGetNumberOfBlocks(index);
	if (nblocks > metaCopy.dataStart)
	{
		buf = ReadBuffer(index, nblocks - 1);
		LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
		if (PageGetFreeSpace(BufferGetPage(buf)) < MAXALIGN(itupSize))
		{
			UnlockReleaseBuffer(buf);
			buf = InvalidBuffer;
		}
	}
	if (!BufferIsValid(buf))
	{
		buf = NewBuffer(index, MAIN_FORKNUM);
		newPage = true;
	}

	state = GenericXLogStart(index);
	page = GenericXLogRegisterBuffer(state, buf, newPage ? GENERIC_XLOG_FULL_IMAGE : 0);
	if (newPage)
		InitPage(buf, page);
	if (PageAddItem(page, (Item) itup, itupSize, InvalidOffsetNumber, false, false) == InvalidOffsetNumber)
		elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

	meta = Tier3PageGetMeta(GenericXLogRegisterBuffer(state, metabuf, 0));
	meta->n++;
	meta->changeCount++;
	GenericXLogFinish(state);

	UnlockReleaseBuffer(buf);
	UnlockReleaseBuffer(metabuf);

	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(insertCtx);

	return false;
}

/*
 * Bulk delete tuples from the index
 */
IndexBulkDeleteResult *
tier3bulkdelete(IndexVacuumInfo *info, IndexBulkDeleteResult *stats,
				IndexBulkDeleteCallback callback, void *callback_state)
{
	Relation	index = info->index;
	Buffer		metabuf;
	Tier3MetaPageData metaCopy;
	BlockNumber nblocks;
	int64		removed = 0;

	if (stats == NULL)
		stats = (IndexBulkDeleteResult *) palloc0(sizeof(IndexBulkDeleteResult));

	metabuf = ReadBuffer(index, TIER3_METAPAGE_BLKNO);
	LockBuffer(metabuf, BUFFER_LOCK_EXCLUSIVE);
	metaCopy = *Tier3PageGetMeta(BufferGetPage(metabuf));

	nblocks = RelationGetNumberOfBlocks(index);
	for (BlockNumber blkno = metaCopy.dataStart; blkno < nblocks; blkno++)
	{
		Buffer		buf;
		Page		page;
		OffsetNumber maxoffno;
		OffsetNumber deletable[MaxOffsetNumber];
		int			ndeletable = 0;

		vacuum_delay_point(false);

		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, info->strategy);
		LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
		page = BufferGetPage(buf);
		maxoffno = PageGetMaxOffsetNumber(page);

		for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			Tier3Tuple	itup = (Tier3Tuple) PageGetItem(page, PageGetItemId(page, offno));

			/* Tombstone from an earlier vacuum */
			if (!ItemPointerIsValid(&itup->heaptid))
				continue;

			if (callback(&itup->heaptid, callback_state))
				deletable[ndeletable++] = offno;
			else
				stats->num_index_tuples++;
		}

		if (ndeletable > 0)
		{
			GenericXLogState *state = GenericXLogStart(index);

			page = GenericXLogRegisterBuffer(state, buf, 0);
			if (TIER3_KEEPS_SLOTS(&metaCopy))
			{
				/* Keep the slot: its position is the graph node id / in its list range */
				for (int j = 0; j < ndeletable; j++)
				{
					Tier3Tuple	itup = (Tier3Tuple) PageGetItem(page, PageGetItemId(page, deletable[j]));

					ItemPointerSetInvalid(&itup->heaptid);
				}
			}
			else
				PageIndexMultiDelete(page, deletable, ndeletable);
			GenericXLogFinish(state);

			stats->tuples_removed += ndeletable;
			removed += ndeletable;
		}

		UnlockReleaseBuffer(buf);
	}

	if (removed > 0)
	{
		GenericXLogState *state = GenericXLogStart(index);
		Tier3MetaPage meta = Tier3PageGetMeta(GenericXLogRegisterBuffer(state, metabuf, 0));

		/* Tombstones still occupy slots (n counts slots) */
		if (!TIER3_KEEPS_SLOTS(&metaCopy))
			meta->n -= removed;
		meta->changeCount++;
		GenericXLogFinish(state);
	}

	UnlockReleaseBuffer(metabuf);

	stats->num_pages = nblocks;
	return stats;
}

/*
 * Clean up after a VACUUM operation
 */
IndexBulkDeleteResult *
tier3vacuumcleanup(IndexVacuumInfo *info, IndexBulkDeleteResult *stats)
{
	Relation	index = info->index;

	if (info->analyze_only)
		return stats;

	if (stats == NULL)
	{
		Tier3MetaPageData meta;

		Tier3ReadMeta(index, &meta);
		stats = (IndexBulkDeleteResult *) palloc0(sizeof(IndexBulkDeleteResult));
		stats->num_index_tuples = meta.n;
	}

	stats->num_pages = RelationGetNumberOfBlocks(index);
	return stats;
}
