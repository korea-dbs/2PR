#ifndef TIER3_H
#define TIER3_H

#include "postgres.h"

#include "access/amapi.h"
#include "access/genam.h"
#include "nodes/execnodes.h"
#include "storage/bufpage.h"
#include "storage/itemptr.h"
#include "storage/lwlock.h"
#include "utils/relcache.h"

/*
 * tier3: 3-tier cascade index (DRAM-PQ / CXL-SQ / SSD-raw)
 *
 * On disk the index stores, for every heap tuple, its TID, a PQ code and an
 * SQ (uint8) code, plus the PQ codebook and SQ parameters. At query time the
 * codes are NOT read through shared_buffers: on first use the index is
 * loaded into two dedicated shared-memory regions mapped by the postmaster
 * (requires shared_preload_libraries = 'vector'):
 *
 *   DRAM region (tier3.dram_node): codebook, SQ params, TIDs, PQ codes
 *   CXL  region (tier3.cxl_node) : SQ codes, read in place during refine
 *
 * The raw vectors stay in the heap (SSD). The index returns the top
 * tier3.beta TIDs with xs_recheckorderby = true and a lower-bound distance
 * of 0, so the executor's reorder queue fetches the raw vectors and reranks
 * them by exact distance.
 *
 * tier3hnsw is the same index plus an HNSW graph (built with exact float
 * distances) that is loaded into the DRAM region next to the PQ codes.
 * Stage 1 then walks the graph with PQ (ADC) distances instead of scanning
 * every code; tier3.alpha doubles as ef_search. Graph node ids are the
 * order of tuples on the data pages, so vacuum tombstones entries (invalid
 * heap TID) instead of removing them, and tuples inserted after the build
 * (ids >= graph n) are scanned flat.
 *
 * tier3ivf adds a coarse quantizer instead: k-means centroids over the raw
 * vectors, with the data pages sorted by list so each list is a contiguous
 * id range. Stage 1 computes exact distances to the centroids, then runs
 * PQ ADC only over the tier3.probes nearest lists (plus the post-build
 * tail). Like tier3hnsw it tombstones on vacuum to keep the id ranges.
 */

#define TIER3_MAGIC_NUMBER		0x7E3C3A11
#define TIER3_VERSION			2
#define TIER3_METAPAGE_BLKNO	0
#define TIER3_PAGE_ID			0xFF8A

#define TIER3_KSUB				256 /* centroids per subspace, fits uint8 */
#define TIER3_DEFAULT_M			16
#define TIER3_MIN_M				1
#define TIER3_MAX_M				256
#define TIER3_MAX_DIM			2000
#define TIER3_MAX_SAMPLES		30000
#define TIER3_KMEANS_ITERS		10

#define TIER3_DEFAULT_ALPHA		200
#define TIER3_DEFAULT_BETA		50

#define TIER3_HNSW_DEFAULT_M	16
#define TIER3_HNSW_MIN_M		2
#define TIER3_HNSW_MAX_M		100
#define TIER3_HNSW_DEFAULT_EFC	64
#define TIER3_HNSW_MIN_EFC		10
#define TIER3_HNSW_MAX_EFC		1000

#define TIER3_IVF_DEFAULT_LISTS	1000
#define TIER3_IVF_MIN_LISTS		1
#define TIER3_IVF_MAX_LISTS		32768
#define TIER3_DEFAULT_PROBES	10

/* Blob chunk size per page (codebook + SQ params, graph) */
#define TIER3_BLOB_CHUNK		(BLCKSZ - 256)

/* Index kinds, one access method each */
typedef enum Tier3Kind
{
	TIER3_KIND_FLAT,
	TIER3_KIND_HNSW,
	TIER3_KIND_IVF
}			Tier3Kind;

/*
 * Shared by tier3 ("m"), tier3hnsw ("pq_m", "m", "ef_construction") and
 * tier3ivf ("pq_m", "lists")
 */
typedef struct Tier3Options
{
	int32		vl_len_;		/* varlena header (do not touch directly!) */
	int			m;				/* number of PQ subspaces */
	int			graphM;			/* HNSW max neighbors per upper layer */
	int			efConstruction; /* HNSW build beam width */
	int			lists;			/* IVF coarse centroids */
}			Tier3Options;

typedef struct Tier3MetaPageData
{
	uint32		magicNumber;
	uint32		version;
	int32		dim;
	int32		m;
	int64		n;				/* live index tuples */
	uint64		buildId;		/* changes on every build */
	uint32		changeCount;	/* bumped on insert/vacuum, forces reload */
	bool		trained;		/* false for an index built on an empty table */
	BlockNumber blobStart;
	uint32		blobBytes;
	BlockNumber dataStart;
	bool		hasGraph;
	BlockNumber graphStart;
	uint64		graphBytes;
	int32		nlists;			/* 0 = no IVF */
	BlockNumber ivfStart;
	uint64		ivfBytes;
}			Tier3MetaPageData;

typedef Tier3MetaPageData * Tier3MetaPage;

/* Graph node ids / IVF list ranges are tuple positions: vacuum must keep slots */
#define TIER3_KEEPS_SLOTS(meta)	((meta)->hasGraph || (meta)->nlists > 0)

typedef struct Tier3PageOpaqueData
{
	uint16		unused;
	uint16		page_id;		/* for identification of tier3 indexes */
}			Tier3PageOpaqueData;

typedef Tier3PageOpaqueData * Tier3PageOpaque;

#define Tier3PageGetOpaque(page)	((Tier3PageOpaque) PageGetSpecialPointer(page))
#define Tier3PageGetMeta(page)	((Tier3MetaPage) PageGetContents(page))

/* Index tuple on a data page: TID, then m PQ bytes, then dim SQ bytes */
typedef struct Tier3TupleData
{
	ItemPointerData heaptid;
	uint8		codes[FLEXIBLE_ARRAY_MEMBER];
}			Tier3TupleData;

typedef Tier3TupleData * Tier3Tuple;

#define TIER3_TUPLE_SIZE(m, dim)	(offsetof(Tier3TupleData, codes) + (m) + (dim))

/*
 * Codebook + SQ params blob layout (floats):
 *   codebook[m][KSUB][dim/m], sq_min[dim], sq_scale[dim]
 */
#define TIER3_BLOB_FLOATS(m, dim)	((Size) (m) * TIER3_KSUB * ((dim) / (m)) + 2 * (Size) (dim))

/*
 * Graph blob layout:
 *   Tier3GraphHeader
 *   uint8 levels[n]                      (MAXALIGN'd)
 *   int32 upperStart[n]                  first upper list of the node, -1 if none
 *   int32 layer0[n][m0]                  -1 padded
 *   int32 upper[nUpperLists][m]          node's layer l list is upperStart + l - 1
 */
typedef struct Tier3GraphHeader
{
	int32		entry;
	int32		maxLevel;
	int32		m;
	int32		m0;
	int64		n;
	int64		nUpperLists;
}			Tier3GraphHeader;

#define TIER3_GRAPH_LEVELS_OFF		MAXALIGN(sizeof(Tier3GraphHeader))
#define TIER3_GRAPH_UPSTART_OFF(h)	(TIER3_GRAPH_LEVELS_OFF + MAXALIGN((Size) (h)->n))
#define TIER3_GRAPH_LAYER0_OFF(h)	(TIER3_GRAPH_UPSTART_OFF(h) + MAXALIGN((Size) (h)->n * sizeof(int32)))
#define TIER3_GRAPH_UPPER_OFF(h)	(TIER3_GRAPH_LAYER0_OFF(h) + (Size) (h)->n * (h)->m0 * sizeof(int32))
#define TIER3_GRAPH_BYTES(h)		(TIER3_GRAPH_UPPER_OFF(h) + (Size) (h)->nUpperLists * (h)->m * sizeof(int32))

/*
 * IVF blob layout:
 *   Tier3IvfHeader
 *   float centroids[nlists][dim]         (MAXALIGN'd)
 *   int64 offsets[nlists + 1]            list l is ids [offsets[l], offsets[l + 1])
 */
typedef struct Tier3IvfHeader
{
	int32		nlists;
	int32		dim;
	int64		n;				/* ids covered by the lists, later ones are the tail */
}			Tier3IvfHeader;

#define TIER3_IVF_CENTROIDS_OFF		MAXALIGN(sizeof(Tier3IvfHeader))
#define TIER3_IVF_OFFSETS_OFF(h)	MAXALIGN(TIER3_IVF_CENTROIDS_OFF + (Size) (h)->nlists * (h)->dim * sizeof(float))
#define TIER3_IVF_BYTES(h)			(TIER3_IVF_OFFSETS_OFF(h) + ((Size) (h)->nlists + 1) * sizeof(int64))

typedef struct Tier3Candidate
{
	float		dist;
	int64		idx;
}			Tier3Candidate;

/* Shared control struct, in Postgres main shared memory */
typedef struct Tier3Shared
{
	LWLock	   *lock;
	bool		loaded;
	Oid			dbid;
	Oid			relid;
	RelFileNumber relNumber;
	uint64		buildId;
	uint32		changeCount;
	int			dim;
	int			m;
	int64		n;
	Size		dramUsed;
	Size		cxlUsed;
	/* offsets into the DRAM region */
	Size		codebookOff;
	Size		sqMinOff;
	Size		sqScaleOff;
	Size		tidsOff;
	Size		pqOff;
	bool		hasGraph;
	Size		graphOff;
	bool		hasIvf;
	Size		ivfOff;
	/* offset into the CXL region */
	Size		sqOff;
	/* offset into the DRAM region: float norm[n] = sum_d scale_d^2 code_d^2 */
	Size		normOff;
}			Tier3Shared;

/* GUCs */
extern int	tier3_alpha;
extern int	tier3_beta;
extern int	tier3_dram_mb;
extern int	tier3_cxl_mb;
extern int	tier3_dram_node;
extern int	tier3_cxl_node;
extern bool tier3_cxl_scalar_access;
extern bool tier3_enable_flat;
extern bool tier3_enable_hnsw;
extern int	tier3_probes;
extern bool tier3_enable_ivf;

/* Stage 2 offload to the XCENA MUs (tier3mu.cpp, make TIER3_MU=1) */
typedef enum Tier3Offload
{
	TIER3_OFFLOAD_OFF,			/* host SqRefine + qsort */
	TIER3_OFFLOAD_PAR,			/* MU float kernel + merge */
	TIER3_OFFLOAD_SWAR,			/* MU int16 SWAR kernel + merge */
	TIER3_OFFLOAD_SWAR_PF,		/* SWAR + prefetch of the next rows */
	TIER3_OFFLOAD_VPE,			/* vector engine dotProduct on FP16 rows */
	TIER3_OFFLOAD_SWAR_TM,		/* SWAR + two-level tree merge in the kernel */
	TIER3_OFFLOAD_PAR_TM		/* float distance + the same tree merge */
}			Tier3Offload;

extern int	tier3_offload;
extern int	tier3_mu_tasks;
extern int	tier3_mu_batch;
extern int	tier3_mu_subs;
extern int	tier3_mu_locality;
extern bool tier3_mu_register_static;
extern int	tier3_mu_group;

/* Host stage 2 (tier3.offload = off) */
typedef enum Tier3CpuKernel
{
	TIER3_CPU_FLOAT,			/* sum_d w_d (qn_d - c_d)^2, compiler vectorized */
	TIER3_CPU_VNNI				/* norm - st * sum_d T8_d c_d, AVX-512 VNNI vpdpbusd */
}			Tier3CpuKernel;

extern int	tier3_cpu_kernel;
extern bool tier3_cpu_topk;
extern char *tier3_mu_kernel;
extern char *tier3_mu_profile_dir;
extern bool tier3_stage2_marker;

/* Mirrored in tier3mu.cpp */
typedef struct Tier3MuConfig
{
	int			mode;			/* Tier3Offload */
	const char *kernelPath;
	int			tasks;
	int			batch;			/* tasks per MU core back to back (pxl default 16) */
	int			subs;			/* Subs for the Job, 0 = pxl default */
	int			spread;			/* LocalityMode: 0 compact, 1 spread */
	int			registerStatic; /* register the resident index as Map input */
	const char *profDir;
	int			group;			/* swar_tm: tasks per merge group */
}			Tier3MuConfig;

typedef struct Tier3MuTimes
{
	double		prepUs;			/* query params + ids written and flushed */
	double		refineUs;		/* refine execute + synchronize */
	double		mergeUs;		/* merge execute + synchronize */
	double		readUs;			/* top beta read back */
}			Tier3MuTimes;

#ifdef TIER3_MU
int			Tier3MuRefine(const Tier3MuConfig * cfg, uint64 key, const uint8 *sq, int64 n, int dim,
						  const float *sqMin, const float *sqScale, const float *q,
						  const Tier3Candidate * cands, int ncands, int beta,
						  Tier3Candidate * out, Tier3MuTimes * times, char *notice, int noticelen,
						  char *err, int errlen);
#endif

/* Regions, mapped in the postmaster and inherited by backends */
extern char *tier3_dram_base;
extern char *tier3_cxl_base;
extern Tier3Shared * tier3_shared;

/* Methods */
void		Tier3Init(void);
int			Tier3GetM(Relation index);
void		Tier3ReadMeta(Relation index, Tier3MetaPageData * meta);
void		Tier3EnsureLoaded(Relation index);
void		Tier3CxlWrite(uint8 *dst, const uint8 *src, Size len);

int			Tier3GetGraphM(Relation index);
int			Tier3GetEfConstruction(Relation index);
int			Tier3GetLists(Relation index);
char	   *Tier3BuildGraph(const float *vecs, int64 n, int dim, int m, int efConstruction, Size *bytes);
int			Tier3GraphSearch(const char *graph, const uint8 *pq, int pqm, const float *table,
							 int ef, Tier3Candidate * out);

IndexBuildResult *tier3build(Relation heap, Relation index, IndexInfo *indexInfo);
IndexBuildResult *tier3hnswbuild(Relation heap, Relation index, IndexInfo *indexInfo);
IndexBuildResult *tier3ivfbuild(Relation heap, Relation index, IndexInfo *indexInfo);
void		tier3buildempty(Relation index);
bool		tier3insert(Relation index, Datum *values, bool *isnull, ItemPointer heap_tid,
						Relation heap, IndexUniqueCheck checkUnique, bool indexUnchanged,
						IndexInfo *indexInfo);
IndexBulkDeleteResult *tier3bulkdelete(IndexVacuumInfo *info, IndexBulkDeleteResult *stats,
									   IndexBulkDeleteCallback callback, void *callback_state);
IndexBulkDeleteResult *tier3vacuumcleanup(IndexVacuumInfo *info, IndexBulkDeleteResult *stats);
IndexScanDesc tier3beginscan(Relation index, int nkeys, int norderbys);
void		tier3rescan(IndexScanDesc scan, ScanKey keys, int nkeys, ScanKey orderbys, int norderbys);
bool		tier3gettuple(IndexScanDesc scan, ScanDirection dir);
void		tier3endscan(IndexScanDesc scan);

#endif
