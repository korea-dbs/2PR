#include "postgres.h"

#include <float.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "access/amapi.h"
#include "access/genam.h"
#include "access/reloptions.h"
#include "commands/vacuum.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "optimizer/optimizer.h"
#include "storage/bufmgr.h"
#include "storage/ipc.h"
#include "storage/lwlock.h"
#include "storage/shmem.h"
#include "tier3.h"
#include "utils/builtins.h"
#include "utils/float.h"
#include "utils/guc.h"
#include "utils/rel.h"
#include "utils/selfuncs.h"
#include "vector.h"

/* From linux/mempolicy.h, to avoid a libnuma dependency */
#define TIER3_MPOL_BIND		2
#define TIER3_MPOL_F_NODE	(1 << 0)
#define TIER3_MPOL_F_ADDR	(1 << 1)
#define TIER3_MAX_NODES		1024

int			tier3_alpha;
int			tier3_beta;
int			tier3_dram_mb;
int			tier3_cxl_mb;
int			tier3_dram_node;
int			tier3_cxl_node;
bool		tier3_cxl_scalar_access;
bool		tier3_enable_flat;
bool		tier3_enable_hnsw;
int			tier3_probes;
bool		tier3_enable_ivf;
int			tier3_offload;
int			tier3_mu_tasks;
int			tier3_mu_batch;
int			tier3_mu_subs;
int			tier3_mu_locality;
bool		tier3_mu_register_static;
int			tier3_mu_group;
int			tier3_cpu_kernel;
bool		tier3_cpu_topk;
char	   *tier3_mu_kernel;
char	   *tier3_mu_profile_dir;
bool		tier3_stage2_marker;

static const struct config_enum_entry tier3_offload_options[] = {
	{"off", TIER3_OFFLOAD_OFF, false},
	{"par", TIER3_OFFLOAD_PAR, false},
	{"swar", TIER3_OFFLOAD_SWAR, false},
	{"swar_pf", TIER3_OFFLOAD_SWAR_PF, false},
	{"vpe", TIER3_OFFLOAD_VPE, false},
	{"swar_tm", TIER3_OFFLOAD_SWAR_TM, false},
	{"par_tm", TIER3_OFFLOAD_PAR_TM, false},
	{NULL, 0, false}
};

static const struct config_enum_entry tier3_cpu_kernel_options[] = {
	{"float", TIER3_CPU_FLOAT, false},
	{"vnni", TIER3_CPU_VNNI, false},
	{NULL, 0, false}
};

static const struct config_enum_entry tier3_locality_options[] = {
	{"compact", 0, false},
	{"spread", 1, false},
	{NULL, 0, false}
};

static bool
check_tier3_offload(int *newval, void **extra, GucSource source)
{
#ifndef TIER3_MU
	if (*newval != TIER3_OFFLOAD_OFF)
	{
		GUC_check_errdetail("This build of vector has no MU offload (make TIER3_MU=1).");
		return false;
	}
#endif
	return true;
}

char	   *tier3_dram_base = NULL;
char	   *tier3_cxl_base = NULL;
Tier3Shared *tier3_shared = NULL;

static relopt_kind tier3_relopt_kind;
static relopt_kind tier3hnsw_relopt_kind;
static relopt_kind tier3ivf_relopt_kind;
static shmem_request_hook_type prev_shmem_request_hook = NULL;
static shmem_startup_hook_type prev_shmem_startup_hook = NULL;

/*
 * Map an anonymous shared region bound to a NUMA node
 *
 * Called in the postmaster, so every backend inherits the same mapping
 * through fork(). Pages are faulted in here, one byte per page: a single
 * byte store is the only access pattern the QEMU cxl-type3 device handles
 * reliably (memset/memcpy into it SIGILL or hang), and it also places every
 * page on the bound node up front.
 */
static char *
MapRegion(int mb, int node, const char *name)
{
	Size		bytes = (Size) mb * 1024 * 1024;
	long		pagesize = sysconf(_SC_PAGESIZE);
	char	   *p;

	p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
	if (p == MAP_FAILED)
		ereport(FATAL,
				(errmsg("tier3: could not map %d MB %s region: %m", mb, name)));

	if (node >= 0)
	{
		unsigned long mask[TIER3_MAX_NODES / (8 * sizeof(unsigned long))] = {0};

		if (node >= TIER3_MAX_NODES)
			ereport(FATAL, (errmsg("tier3: invalid NUMA node %d", node)));

		mask[node / (8 * sizeof(unsigned long))] |= 1UL << (node % (8 * sizeof(unsigned long)));
		if (syscall(SYS_mbind, p, bytes, TIER3_MPOL_BIND, mask, TIER3_MAX_NODES + 1, 0) != 0)
			ereport(FATAL,
					(errmsg("tier3: could not bind %s region to NUMA node %d: %m", name, node)));
	}

	for (Size off = 0; off < bytes; off += pagesize)
		((volatile char *) p)[off] = 0;

	ereport(LOG,
			(errmsg("tier3: mapped %d MB %s region on NUMA node %d", mb, name, node)));
	return p;
}

/*
 * NUMA node the page at addr actually lives on (-1 if unknown)
 */
static int
NodeOfAddress(void *addr)
{
	int			node = -1;

	if (addr == NULL || syscall(SYS_get_mempolicy, &node, NULL, 0, addr, TIER3_MPOL_F_NODE | TIER3_MPOL_F_ADDR) != 0)
		return -1;
	return node;
}

static void
tier3_shmem_request(void)
{
	if (prev_shmem_request_hook)
		prev_shmem_request_hook();

	RequestAddinShmemSpace(MAXALIGN(sizeof(Tier3Shared)));
	RequestNamedLWLockTranche("tier3", 1);
}

static void
tier3_shmem_startup(void)
{
	bool		found;

	if (prev_shmem_startup_hook)
		prev_shmem_startup_hook();

	LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
	tier3_shared = ShmemInitStruct("tier3", sizeof(Tier3Shared), &found);
	if (!found)
	{
		MemSet(tier3_shared, 0, sizeof(Tier3Shared));
		tier3_shared->lock = &(GetNamedLWLockTranche("tier3"))->lock;
	}
	LWLockRelease(AddinShmemInitLock);
}

/*
 * Initialize index options and variables
 */
void
Tier3Init(void)
{
	tier3_relopt_kind = add_reloption_kind();
	add_int_reloption(tier3_relopt_kind, "m", "Number of PQ subspaces",
					  TIER3_DEFAULT_M, TIER3_MIN_M, TIER3_MAX_M, AccessExclusiveLock);

	tier3hnsw_relopt_kind = add_reloption_kind();
	add_int_reloption(tier3hnsw_relopt_kind, "pq_m", "Number of PQ subspaces",
					  TIER3_DEFAULT_M, TIER3_MIN_M, TIER3_MAX_M, AccessExclusiveLock);
	add_int_reloption(tier3hnsw_relopt_kind, "m", "Max number of graph neighbors per upper layer",
					  TIER3_HNSW_DEFAULT_M, TIER3_HNSW_MIN_M, TIER3_HNSW_MAX_M, AccessExclusiveLock);
	add_int_reloption(tier3hnsw_relopt_kind, "ef_construction", "Size of the dynamic candidate list for construction",
					  TIER3_HNSW_DEFAULT_EFC, TIER3_HNSW_MIN_EFC, TIER3_HNSW_MAX_EFC, AccessExclusiveLock);

	tier3ivf_relopt_kind = add_reloption_kind();
	add_int_reloption(tier3ivf_relopt_kind, "pq_m", "Number of PQ subspaces",
					  TIER3_DEFAULT_M, TIER3_MIN_M, TIER3_MAX_M, AccessExclusiveLock);
	add_int_reloption(tier3ivf_relopt_kind, "lists", "Number of inverted lists",
					  TIER3_IVF_DEFAULT_LISTS, TIER3_IVF_MIN_LISTS, TIER3_IVF_MAX_LISTS, AccessExclusiveLock);

	DefineCustomIntVariable("tier3.alpha", "Sets the number of PQ candidates passed to SQ refine",
							"For tier3hnsw this is also the graph search width (ef_search).", &tier3_alpha,
							TIER3_DEFAULT_ALPHA, 1, 100000, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.enable_flat", "Enables the planner's use of tier3 indexes",
							 NULL, &tier3_enable_flat,
							 true, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.enable_hnsw", "Enables the planner's use of tier3hnsw indexes",
							 NULL, &tier3_enable_hnsw,
							 true, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.enable_ivf", "Enables the planner's use of tier3ivf indexes",
							 NULL, &tier3_enable_ivf,
							 true, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.probes", "Sets the number of lists tier3ivf scans",
							NULL, &tier3_probes,
							TIER3_DEFAULT_PROBES, 1, TIER3_IVF_MAX_LISTS, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.beta", "Sets the number of SQ candidates passed to raw rerank",
							"Values above tier3.alpha are capped at tier3.alpha.", &tier3_beta,
							TIER3_DEFAULT_BETA, 1, 100000, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.dram_mb", "Size of the DRAM region (PQ codes, TIDs, codebook)",
							NULL, &tier3_dram_mb,
							256, 1, INT_MAX / 2, PGC_POSTMASTER, GUC_UNIT_MB, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.cxl_mb", "Size of the CXL region (SQ codes)",
							NULL, &tier3_cxl_mb,
							1024, 1, INT_MAX / 2, PGC_POSTMASTER, GUC_UNIT_MB, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.dram_node", "NUMA node for the DRAM region (-1 = no binding)",
							NULL, &tier3_dram_node,
							0, -1, TIER3_MAX_NODES - 1, PGC_POSTMASTER, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.cxl_node", "NUMA node for the CXL region (-1 = no binding)",
							NULL, &tier3_cxl_node,
							1, -1, TIER3_MAX_NODES - 1, PGC_POSTMASTER, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.cxl_scalar_access", "Access the CXL region with byte loads/stores only",
							 "Workaround for the QEMU cxl-type3 device, which cannot take vector or bulk accesses.",
							 &tier3_cxl_scalar_access,
							 false, PGC_POSTMASTER, 0, NULL, NULL, NULL);

	DefineCustomEnumVariable("tier3.offload", "Where stage 2 (SQ refine) runs",
							 "off = host CPU, par = MU float kernel, swar = MU int16 SWAR kernel (both + MU merge).",
							 &tier3_offload, TIER3_OFFLOAD_OFF, tier3_offload_options,
							 PGC_USERSET, 0, check_tier3_offload, NULL, NULL);

	DefineCustomIntVariable("tier3.mu_tasks", "Number of MU tasks for the stage 2 refine kernel",
							NULL, &tier3_mu_tasks,
							64, 1, 4096, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.mu_batch", "Tasks each MU core runs back to back (Map batch size)",
							"pxl's default is 16, which runs 64 tasks on only 4 cores; 1 gives every task its own core.",
							&tier3_mu_batch,
							1, 1, 1024, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.mu_subs", "Subs reserved by the backend's MU Job (0 = pxl default)",
							NULL, &tier3_mu_subs,
							0, 0, 64, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomEnumVariable("tier3.mu_locality", "Task placement over Subs/Clusters (Map locality mode)",
							 NULL, &tier3_mu_locality, 0, tier3_locality_options,
							 PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.mu_register_static", "Register the resident SQ copy as a Map input",
							 "Off registers only the per-query buffers, to test whether synchronizing the whole resident index at every execute costs time on the device.",
							 &tier3_mu_register_static,
							 true, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomStringVariable("tier3.mu_kernel", "Path of the MU kernel binary (mu_kernel.mubin)",
							   NULL, &tier3_mu_kernel,
							   "", PGC_SUSET, 0, NULL, NULL, NULL);

	DefineCustomStringVariable("tier3.mu_profile_dir", "If set, export XPTI profiles of every offloaded query here",
							   NULL, &tier3_mu_profile_dir,
							   "", PGC_SUSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.stage2_marker", "Bracket stage 2 with marker syscalls for an external tracer",
							 "Issues syscall(5000) before and syscall(5001) after stage 2 (both just fail with ENOSYS).",
							 &tier3_stage2_marker,
							 false, PGC_SUSET, 0, NULL, NULL, NULL);

	DefineCustomIntVariable("tier3.mu_group", "Tasks per merge group for tier3.offload = swar_tm",
							NULL, &tier3_mu_group,
							8, 1, 1024, PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomEnumVariable("tier3.cpu_kernel", "Host stage 2 distance kernel (tier3.offload = off)",
							 "float = sum w (qn - c)^2 as before; vnni = norm - st * sum T8 c with AVX-512 VNNI (falls back to scalar int8 if the CPU lacks it).",
							 &tier3_cpu_kernel, TIER3_CPU_FLOAT, tier3_cpu_kernel_options,
							 PGC_USERSET, 0, NULL, NULL, NULL);

	DefineCustomBoolVariable("tier3.cpu_topk", "Select the top beta of stage 2 with a heap instead of sorting all alpha",
							 NULL, &tier3_cpu_topk,
							 false, PGC_USERSET, 0, NULL, NULL, NULL);

	MarkGUCPrefixReserved("tier3");

	if (process_shared_preload_libraries_in_progress)
	{
		prev_shmem_request_hook = shmem_request_hook;
		shmem_request_hook = tier3_shmem_request;
		prev_shmem_startup_hook = shmem_startup_hook;
		shmem_startup_hook = tier3_shmem_startup;

		tier3_dram_base = MapRegion(tier3_dram_mb, tier3_dram_node, "DRAM");
		tier3_cxl_base = MapRegion(tier3_cxl_mb, tier3_cxl_node, "CXL");
	}
}

/*
 * Copy into the CXL region
 */
void
Tier3CxlWrite(uint8 *dst, const uint8 *src, Size len)
{
	if (tier3_cxl_scalar_access)
	{
		volatile uint8 *vdst = dst;

		for (Size i = 0; i < len; i++)
			vdst[i] = src[i];
	}
	else
		memcpy(dst, src, len);
}

/*
 * Get the number of PQ subspaces
 */
int
Tier3GetM(Relation index)
{
	Tier3Options *opts = (Tier3Options *) index->rd_options;

	if (opts)
		return opts->m;

	return TIER3_DEFAULT_M;
}

int
Tier3GetGraphM(Relation index)
{
	Tier3Options *opts = (Tier3Options *) index->rd_options;

	if (opts && opts->graphM > 0)
		return opts->graphM;

	return TIER3_HNSW_DEFAULT_M;
}

int
Tier3GetEfConstruction(Relation index)
{
	Tier3Options *opts = (Tier3Options *) index->rd_options;

	if (opts && opts->efConstruction > 0)
		return opts->efConstruction;

	return TIER3_HNSW_DEFAULT_EFC;
}

int
Tier3GetLists(Relation index)
{
	Tier3Options *opts = (Tier3Options *) index->rd_options;

	if (opts && opts->lists > 0)
		return opts->lists;

	return TIER3_IVF_DEFAULT_LISTS;
}

/*
 * Read the metapage
 */
void
Tier3ReadMeta(Relation index, Tier3MetaPageData * meta)
{
	Buffer		buf = ReadBuffer(index, TIER3_METAPAGE_BLKNO);

	LockBuffer(buf, BUFFER_LOCK_SHARE);
	*meta = *Tier3PageGetMeta(BufferGetPage(buf));
	UnlockReleaseBuffer(buf);

	if (meta->magicNumber != TIER3_MAGIC_NUMBER)
		elog(ERROR, "tier3 index is not valid");
}

/*
 * Copy a blob (one item per page) into dst
 */
static void
ReadBlobInto(Relation index, BlockNumber start, Size bytes, char *dst, BufferAccessStrategy bas)
{
	Size		done = 0;

	for (BlockNumber blkno = start; done < bytes; blkno++)
	{
		Buffer		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, bas);
		Page		page;
		ItemId		itemid;

		CHECK_FOR_INTERRUPTS();

		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		itemid = PageGetItemId(page, FirstOffsetNumber);
		memcpy(dst + done, PageGetItem(page, itemid), ItemIdGetLength(itemid));
		done += ItemIdGetLength(itemid);
		UnlockReleaseBuffer(buf);
	}
}

static bool
LoadedIsCurrent(Relation index, Tier3MetaPageData * meta)
{
	return tier3_shared->loaded &&
		tier3_shared->dbid == MyDatabaseId &&
		tier3_shared->relid == RelationGetRelid(index) &&
		tier3_shared->relNumber == index->rd_locator.relNumber &&
		tier3_shared->buildId == meta->buildId &&
		tier3_shared->changeCount == meta->changeCount;
}

/*
 * Load the index into the DRAM and CXL regions
 *
 * Holds a share lock on the metapage throughout, which blocks inserts and
 * vacuum (they lock the metapage exclusively first), so the data pages
 * can't change under the copy.
 */
static void
LoadIndex(Relation index)
{
	Buffer		metabuf;
	Tier3MetaPageData meta;
	BufferAccessStrategy bas = GetAccessStrategy(BAS_BULKREAD);
	BlockNumber nblocks;
	Size		blobBytes;
	Size		dramUsed;
	Size		cxlUsed;
	Size		codebookOff;
	Size		tidsOff;
	Size		pqOff;
	Size		graphOff;
	Size		ivfOff;
	Size		normOff;
	ItemPointerData *tids;
	uint8	   *pq;
	uint8	   *sq;
	int64		i = 0;

	tier3_shared->loaded = false;

	metabuf = ReadBuffer(index, TIER3_METAPAGE_BLKNO);
	LockBuffer(metabuf, BUFFER_LOCK_SHARE);
	meta = *Tier3PageGetMeta(BufferGetPage(metabuf));

	blobBytes = meta.trained ? TIER3_BLOB_FLOATS(meta.m, meta.dim) * sizeof(float) : 0;
	codebookOff = 0;
	tidsOff = MAXALIGN(codebookOff + blobBytes);
	pqOff = MAXALIGN(tidsOff + meta.n * sizeof(ItemPointerData));
	graphOff = MAXALIGN(pqOff + meta.n * meta.m);
	ivfOff = MAXALIGN(graphOff + (meta.hasGraph ? meta.graphBytes : 0));
	normOff = MAXALIGN(ivfOff + (meta.nlists > 0 ? meta.ivfBytes : 0));
	dramUsed = normOff + meta.n * sizeof(float);
	cxlUsed = meta.n * meta.dim;

	if (dramUsed > (Size) tier3_dram_mb * 1024 * 1024)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("tier3 DRAM region needs %zu MB, tier3.dram_mb is %d MB",
						dramUsed / (1024 * 1024) + 1, tier3_dram_mb)));
	if (cxlUsed > (Size) tier3_cxl_mb * 1024 * 1024)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("tier3 CXL region needs %zu MB, tier3.cxl_mb is %d MB",
						cxlUsed / (1024 * 1024) + 1, tier3_cxl_mb)));

	tids = (ItemPointerData *) (tier3_dram_base + tidsOff);
	pq = (uint8 *) (tier3_dram_base + pqOff);
	sq = (uint8 *) tier3_cxl_base;

	/* Codebook and SQ params, graph, IVF centroids and list ranges */
	ReadBlobInto(index, meta.blobStart, blobBytes, tier3_dram_base + codebookOff, bas);
	if (meta.hasGraph)
		ReadBlobInto(index, meta.graphStart, meta.graphBytes, tier3_dram_base + graphOff, bas);
	if (meta.nlists > 0)
		ReadBlobInto(index, meta.ivfStart, meta.ivfBytes, tier3_dram_base + ivfOff, bas);

	/* TIDs and PQ codes to DRAM, SQ codes to CXL */
	nblocks = RelationGetNumberOfBlocks(index);
	for (BlockNumber blkno = meta.dataStart; blkno < nblocks; blkno++)
	{
		Buffer		buf = ReadBufferExtended(index, MAIN_FORKNUM, blkno, RBM_NORMAL, bas);
		Page		page;
		OffsetNumber maxoffno;

		CHECK_FOR_INTERRUPTS();

		LockBuffer(buf, BUFFER_LOCK_SHARE);
		page = BufferGetPage(buf);
		maxoffno = PageGetMaxOffsetNumber(page);

		for (OffsetNumber offno = FirstOffsetNumber; offno <= maxoffno; offno = OffsetNumberNext(offno))
		{
			Tier3Tuple	itup = (Tier3Tuple) PageGetItem(page, PageGetItemId(page, offno));

			if (i >= meta.n)
				elog(ERROR, "tier3 index has more tuples than its metapage count");

			tids[i] = itup->heaptid;
			memcpy(pq + i * meta.m, itup->codes, meta.m);
			Tier3CxlWrite(sq + i * meta.dim, itup->codes + meta.m, meta.dim);
			i++;
		}

		UnlockReleaseBuffer(buf);
	}

	if (i != meta.n)
		elog(ERROR, "tier3 index has " INT64_FORMAT " tuples, metapage says " INT64_FORMAT, i, meta.n);

	/* Per-row term of the expanded SQ distance, for the integer kernels */
	if (meta.trained)
	{
		const float *scale = (const float *) (tier3_dram_base + codebookOff) +
			(Size) meta.m * TIER3_KSUB * (meta.dim / meta.m) + meta.dim;
		float	   *norm = (float *) (tier3_dram_base + normOff);
		float	   *w = palloc(sizeof(float) * meta.dim);

		for (int d = 0; d < meta.dim; d++)
			w[d] = scale[d] * scale[d];
		for (int64 r = 0; r < meta.n; r++)
		{
			const volatile uint8 *c = sq + r * meta.dim;
			float		nn = 0;

			for (int d = 0; d < meta.dim; d++)
				nn += w[d] * (float) c[d] * (float) c[d];
			norm[r] = nn;
		}
		pfree(w);
	}

	UnlockReleaseBuffer(metabuf);
	FreeAccessStrategy(bas);

	tier3_shared->dbid = MyDatabaseId;
	tier3_shared->relid = RelationGetRelid(index);
	tier3_shared->relNumber = index->rd_locator.relNumber;
	tier3_shared->buildId = meta.buildId;
	tier3_shared->changeCount = meta.changeCount;
	tier3_shared->dim = meta.dim;
	tier3_shared->m = meta.m;
	tier3_shared->n = meta.n;
	tier3_shared->dramUsed = dramUsed;
	tier3_shared->cxlUsed = cxlUsed;
	tier3_shared->codebookOff = codebookOff;
	tier3_shared->sqMinOff = codebookOff + (Size) meta.m * TIER3_KSUB * (meta.dim / meta.m) * sizeof(float);
	tier3_shared->sqScaleOff = tier3_shared->sqMinOff + meta.dim * sizeof(float);
	tier3_shared->tidsOff = tidsOff;
	tier3_shared->pqOff = pqOff;
	tier3_shared->hasGraph = meta.hasGraph;
	tier3_shared->graphOff = graphOff;
	tier3_shared->hasIvf = meta.nlists > 0;
	tier3_shared->ivfOff = ivfOff;
	tier3_shared->sqOff = 0;
	tier3_shared->normOff = normOff;
	tier3_shared->loaded = true;

	ereport(LOG,
			(errmsg("tier3: loaded index \"%s\": " INT64_FORMAT " tuples, %zu KB DRAM, %zu KB CXL",
					RelationGetRelationName(index), meta.n, dramUsed / 1024, cxlUsed / 1024)));
}

/*
 * Make sure the regions hold this index; returns holding tier3 lock shared
 *
 * Only one index is resident at a time. Scanning another tier3 index
 * evicts it (reload on next use).
 */
void
Tier3EnsureLoaded(Relation index)
{
	if (tier3_shared == NULL || tier3_dram_base == NULL)
		ereport(ERROR,
				(errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
				 errmsg("tier3 requires shared_preload_libraries = 'vector'")));

	for (;;)
	{
		Tier3MetaPageData meta;

		Tier3ReadMeta(index, &meta);

		LWLockAcquire(tier3_shared->lock, LW_SHARED);
		if (LoadedIsCurrent(index, &meta))
			return;
		LWLockRelease(tier3_shared->lock);

		LWLockAcquire(tier3_shared->lock, LW_EXCLUSIVE);
		Tier3ReadMeta(index, &meta);
		if (!LoadedIsCurrent(index, &meta))
			LoadIndex(index);
		LWLockRelease(tier3_shared->lock);
	}
}

/*
 * Report region placement and what is loaded
 */
FUNCTION_PREFIX PG_FUNCTION_INFO_V1(tier3_status);
Datum
tier3_status(PG_FUNCTION_ARGS)
{
	StringInfoData buf;

	if (tier3_shared == NULL || tier3_dram_base == NULL)
		PG_RETURN_TEXT_P(cstring_to_text("tier3 regions not mapped (add 'vector' to shared_preload_libraries)"));

	initStringInfo(&buf);
	appendStringInfo(&buf, "DRAM region: %d MB, bound node %d, resident node %d\n",
					 tier3_dram_mb, tier3_dram_node, NodeOfAddress(tier3_dram_base));
	appendStringInfo(&buf, "CXL region: %d MB, bound node %d, resident node %d, scalar access %s\n",
					 tier3_cxl_mb, tier3_cxl_node, NodeOfAddress(tier3_cxl_base),
					 tier3_cxl_scalar_access ? "on" : "off");

	LWLockAcquire(tier3_shared->lock, LW_SHARED);
	if (tier3_shared->loaded)
		appendStringInfo(&buf, "loaded: index %u (%s), n=" INT64_FORMAT ", dim=%d, pq_m=%d, DRAM used %zu KB, CXL used %zu KB",
						 tier3_shared->relid,
						 tier3_shared->hasGraph ? "graph" : tier3_shared->hasIvf ? "ivf" : "flat",
						 tier3_shared->n, tier3_shared->dim, tier3_shared->m,
						 tier3_shared->dramUsed / 1024, tier3_shared->cxlUsed / 1024);
	else
		appendStringInfoString(&buf, "loaded: none");
	LWLockRelease(tier3_shared->lock);

	PG_RETURN_TEXT_P(cstring_to_text(buf.data));
}

/*
 * Estimate the cost of an index scan
 *
 * Codes are scanned from the DRAM/CXL regions, not index pages, and at most
 * tier3.beta tuples come back, each costing one heap fetch for the rerank.
 */
static void
CostEstimate(PlannerInfo *root, IndexPath *path, double loop_count,
			 Cost *indexStartupCost, Cost *indexTotalCost,
			 Selectivity *indexSelectivity, double *indexCorrelation,
			 double *indexPages, Tier3Kind kind)
{
	double		ntuples = Max(path->indexinfo->tuples, 1);
	int			beta = Min(tier3_beta, tier3_alpha);
	bool		enabled = kind == TIER3_KIND_HNSW ? tier3_enable_hnsw :
		kind == TIER3_KIND_IVF ? tier3_enable_ivf : tier3_enable_flat;

	/* Never use index without order, or when disabled */
	if (path->indexorderbys == NIL || !enabled)
	{
		*indexStartupCost = get_float8_infinity();
		*indexTotalCost = get_float8_infinity();
		*indexSelectivity = 0;
		*indexCorrelation = 0;
		*indexPages = 0;
#if PG_VERSION_NUM >= 180000
		path->path.disabled_nodes = 2;
#endif
		return;
	}

	/*
	 * Flat scans every PQ code; the graph visits roughly alpha * m0 nodes;
	 * IVF scans the probed fraction of the codes
	 */
	if (kind == TIER3_KIND_HNSW)
		*indexStartupCost = Min(ntuples, tier3_alpha * 32.0) * cpu_operator_cost * 0.1 + tier3_alpha * cpu_operator_cost;
	else if (kind == TIER3_KIND_IVF)
	{
		Relation	index = index_open(path->indexinfo->indexoid, NoLock);
		int			lists = Tier3GetLists(index);

		index_close(index, NoLock);
		*indexStartupCost = (ntuples * Min((double) tier3_probes / lists, 1.0) + lists) * cpu_operator_cost * 0.1 +
			tier3_alpha * cpu_operator_cost;
	}
	else
		*indexStartupCost = ntuples * cpu_operator_cost * 0.1 + tier3_alpha * cpu_operator_cost;
	*indexTotalCost = *indexStartupCost + beta * cpu_index_tuple_cost;
	*indexSelectivity = Min(beta / ntuples, 1.0);
	*indexCorrelation = 0;
	*indexPages = 0;
}

static void
tier3costestimate(PlannerInfo *root, IndexPath *path, double loop_count,
				  Cost *indexStartupCost, Cost *indexTotalCost,
				  Selectivity *indexSelectivity, double *indexCorrelation,
				  double *indexPages)
{
	CostEstimate(root, path, loop_count, indexStartupCost, indexTotalCost,
				 indexSelectivity, indexCorrelation, indexPages, TIER3_KIND_FLAT);
}

static void
tier3hnswcostestimate(PlannerInfo *root, IndexPath *path, double loop_count,
					  Cost *indexStartupCost, Cost *indexTotalCost,
					  Selectivity *indexSelectivity, double *indexCorrelation,
					  double *indexPages)
{
	CostEstimate(root, path, loop_count, indexStartupCost, indexTotalCost,
				 indexSelectivity, indexCorrelation, indexPages, TIER3_KIND_HNSW);
}

static void
tier3ivfcostestimate(PlannerInfo *root, IndexPath *path, double loop_count,
					 Cost *indexStartupCost, Cost *indexTotalCost,
					 Selectivity *indexSelectivity, double *indexCorrelation,
					 double *indexPages)
{
	CostEstimate(root, path, loop_count, indexStartupCost, indexTotalCost,
				 indexSelectivity, indexCorrelation, indexPages, TIER3_KIND_IVF);
}

/*
 * Parse and validate the reloptions
 */
static bytea *
tier3options(Datum reloptions, bool validate)
{
	static const relopt_parse_elt tab[] = {
		{"m", RELOPT_TYPE_INT, offsetof(Tier3Options, m)},
	};

	return (bytea *) build_reloptions(reloptions, validate,
									  tier3_relopt_kind,
									  sizeof(Tier3Options),
									  tab, lengthof(tab));
}

static bytea *
tier3hnswoptions(Datum reloptions, bool validate)
{
	static const relopt_parse_elt tab[] = {
		{"pq_m", RELOPT_TYPE_INT, offsetof(Tier3Options, m)},
		{"m", RELOPT_TYPE_INT, offsetof(Tier3Options, graphM)},
		{"ef_construction", RELOPT_TYPE_INT, offsetof(Tier3Options, efConstruction)},
	};

	return (bytea *) build_reloptions(reloptions, validate,
									  tier3hnsw_relopt_kind,
									  sizeof(Tier3Options),
									  tab, lengthof(tab));
}

static bytea *
tier3ivfoptions(Datum reloptions, bool validate)
{
	static const relopt_parse_elt tab[] = {
		{"pq_m", RELOPT_TYPE_INT, offsetof(Tier3Options, m)},
		{"lists", RELOPT_TYPE_INT, offsetof(Tier3Options, lists)},
	};

	return (bytea *) build_reloptions(reloptions, validate,
									  tier3ivf_relopt_kind,
									  sizeof(Tier3Options),
									  tab, lengthof(tab));
}

/*
 * Validate catalog entries for the specified operator class
 */
static bool
tier3validate(Oid opclassoid)
{
	return true;
}

/*
 * Define index handler
 *
 * See https://www.postgresql.org/docs/current/index-api.html
 */
static IndexAmRoutine *
MakeAmRoutine(Tier3Kind kind)
{
	IndexAmRoutine *amroutine = makeNode(IndexAmRoutine);

	amroutine->amstrategies = 0;
	amroutine->amsupport = 1;
	amroutine->amoptsprocnum = 0;
	amroutine->amcanorder = false;
	amroutine->amcanorderbyop = true;
	amroutine->amcanhash = false;
	amroutine->amconsistentequality = false;
	amroutine->amconsistentordering = false;
	amroutine->amcanbackward = false;
	amroutine->amcanunique = false;
	amroutine->amcanmulticol = false;
	amroutine->amoptionalkey = true;
	amroutine->amsearcharray = false;
	amroutine->amsearchnulls = false;
	amroutine->amstorage = false;
	amroutine->amclusterable = false;
	amroutine->ampredlocks = false;
	amroutine->amcanparallel = false;
	amroutine->amcanbuildparallel = false;
	amroutine->amcaninclude = false;
	amroutine->amusemaintenanceworkmem = false;
	amroutine->amsummarizing = false;
	amroutine->amparallelvacuumoptions = VACUUM_OPTION_NO_PARALLEL;
	amroutine->amkeytype = InvalidOid;

	/* Interface functions */
	amroutine->ambuild = kind == TIER3_KIND_HNSW ? tier3hnswbuild :
		kind == TIER3_KIND_IVF ? tier3ivfbuild : tier3build;
	amroutine->ambuildempty = tier3buildempty;
	amroutine->aminsert = tier3insert;
	amroutine->aminsertcleanup = NULL;
	amroutine->ambulkdelete = tier3bulkdelete;
	amroutine->amvacuumcleanup = tier3vacuumcleanup;
	amroutine->amcanreturn = NULL;
	amroutine->amcostestimate = kind == TIER3_KIND_HNSW ? tier3hnswcostestimate :
		kind == TIER3_KIND_IVF ? tier3ivfcostestimate : tier3costestimate;
	amroutine->amgettreeheight = NULL;
	amroutine->amoptions = kind == TIER3_KIND_HNSW ? tier3hnswoptions :
		kind == TIER3_KIND_IVF ? tier3ivfoptions : tier3options;
	amroutine->amproperty = NULL;
	amroutine->ambuildphasename = NULL;
	amroutine->amvalidate = tier3validate;
	amroutine->amadjustmembers = NULL;
	amroutine->ambeginscan = tier3beginscan;
	amroutine->amrescan = tier3rescan;
	amroutine->amgettuple = tier3gettuple;
	amroutine->amgetbitmap = NULL;
	amroutine->amendscan = tier3endscan;
	amroutine->ammarkpos = NULL;
	amroutine->amrestrpos = NULL;
	amroutine->amestimateparallelscan = NULL;
	amroutine->aminitparallelscan = NULL;
	amroutine->amparallelrescan = NULL;
	amroutine->amtranslatestrategy = NULL;
	amroutine->amtranslatecmptype = NULL;

	return amroutine;
}

FUNCTION_PREFIX PG_FUNCTION_INFO_V1(tier3handler);
Datum
tier3handler(PG_FUNCTION_ARGS)
{
	PG_RETURN_POINTER(MakeAmRoutine(TIER3_KIND_FLAT));
}

FUNCTION_PREFIX PG_FUNCTION_INFO_V1(tier3hnswhandler);
Datum
tier3hnswhandler(PG_FUNCTION_ARGS)
{
	PG_RETURN_POINTER(MakeAmRoutine(TIER3_KIND_HNSW));
}

FUNCTION_PREFIX PG_FUNCTION_INFO_V1(tier3ivfhandler);
Datum
tier3ivfhandler(PG_FUNCTION_ARGS)
{
	PG_RETURN_POINTER(MakeAmRoutine(TIER3_KIND_IVF));
}
