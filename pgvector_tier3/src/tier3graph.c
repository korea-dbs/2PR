#include "postgres.h"

#include <float.h>
#include <math.h>

#include "common/pg_prng.h"
#include "miscadmin.h"
#include "tier3.h"
#include "utils/memutils.h"

/*
 * HNSW graph for tier3hnsw
 *
 * Built in memory with exact float L2 distances (the raw vectors are only
 * read once, at build time), then serialized into one blob (layout in
 * tier3.h). Searched with PQ ADC distances over the copy in the DRAM region.
 */

typedef struct HItem
{
	float		dist;
	int32		id;
}			HItem;

/* Growable binary heap; max-heap if isMax, else min-heap */
typedef struct HHeap
{
	HItem	   *items;
	int			len;
	int			cap;
	bool		isMax;
}			HHeap;

static inline bool
HBefore(const HHeap * h, const HItem * a, const HItem * b)
{
	return h->isMax ? a->dist > b->dist : a->dist < b->dist;
}

static void
HInit(HHeap * h, int cap, bool isMax)
{
	h->items = palloc(sizeof(HItem) * cap);
	h->len = 0;
	h->cap = cap;
	h->isMax = isMax;
}

static void
HPush(HHeap * h, float dist, int32 id)
{
	int			i;

	if (h->len == h->cap)
	{
		h->cap *= 2;
		h->items = repalloc_huge(h->items, sizeof(HItem) * h->cap);
	}

	i = h->len++;
	h->items[i].dist = dist;
	h->items[i].id = id;
	while (i > 0)
	{
		int			parent = (i - 1) / 2;
		HItem		tmp;

		if (!HBefore(h, &h->items[i], &h->items[parent]))
			break;
		tmp = h->items[i];
		h->items[i] = h->items[parent];
		h->items[parent] = tmp;
		i = parent;
	}
}

static HItem
HPop(HHeap * h)
{
	HItem		top = h->items[0];
	int			i = 0;

	h->items[0] = h->items[--h->len];
	for (;;)
	{
		int			l = 2 * i + 1;
		int			r = l + 1;
		int			best = i;
		HItem		tmp;

		if (l < h->len && HBefore(h, &h->items[l], &h->items[best]))
			best = l;
		if (r < h->len && HBefore(h, &h->items[r], &h->items[best]))
			best = r;
		if (best == i)
			break;
		tmp = h->items[i];
		h->items[i] = h->items[best];
		h->items[best] = tmp;
		i = best;
	}
	return top;
}

static int
CompareHItems(const void *a, const void *b)
{
	float		da = ((const HItem *) a)->dist;
	float		db = ((const HItem *) b)->dist;

	return (da > db) - (da < db);
}

/* ---------------------------------------------------------------------- */
/* Build                                                                  */
/* ---------------------------------------------------------------------- */

typedef struct GraphBuild
{
	const float *vecs;
	int			dim;
	int64		n;
	int			m;
	int			m0;
	int			efc;
	uint8	   *levels;
	int32	   *upperStart;
	int32	   *layer0;
	int32	   *upper;
	uint32	   *visited;
	uint32		epoch;
}			GraphBuild;

static inline float
L2(const float *a, const float *b, int dim)
{
	float		d = 0;

	for (int i = 0; i < dim; i++)
	{
		float		diff = a[i] - b[i];

		d += diff * diff;
	}
	return d;
}

#define VEC(gb, id)	((gb)->vecs + (Size) (id) * (gb)->dim)

static inline int32 *
NeighborList(GraphBuild * gb, int32 id, int layer, int *maxlen)
{
	if (layer == 0)
	{
		*maxlen = gb->m0;
		return gb->layer0 + (Size) id * gb->m0;
	}
	*maxlen = gb->m;
	return gb->upper + ((Size) gb->upperStart[id] + layer - 1) * gb->m;
}

static inline int
ListLength(const int32 *list, int maxlen)
{
	int			len = 0;

	while (len < maxlen && list[len] >= 0)
		len++;
	return len;
}

/*
 * Beam search on one layer; returns the ef nearest found, unsorted
 */
static int
SearchLayerExact(GraphBuild * gb, const float *q, HItem * eps, int neps, int ef, int layer, HItem * out)
{
	HHeap		cand;
	HHeap		res;
	int			n;

	HInit(&cand, Max(ef * 2, 64), false);
	HInit(&res, ef + 1, true);

	gb->epoch++;
	for (int i = 0; i < neps; i++)
	{
		gb->visited[eps[i].id] = gb->epoch;
		HPush(&cand, eps[i].dist, eps[i].id);
		HPush(&res, eps[i].dist, eps[i].id);
		if (res.len > ef)
			HPop(&res);
	}

	while (cand.len > 0)
	{
		HItem		c = HPop(&cand);
		int			maxlen;
		int32	   *list;

		if (res.len >= ef && c.dist > res.items[0].dist)
			break;

		list = NeighborList(gb, c.id, layer, &maxlen);
		for (int j = 0; j < maxlen && list[j] >= 0; j++)
		{
			int32		e = list[j];
			float		d;

			if (gb->visited[e] == gb->epoch)
				continue;
			gb->visited[e] = gb->epoch;

			d = L2(q, VEC(gb, e), gb->dim);
			if (res.len < ef || d < res.items[0].dist)
			{
				HPush(&cand, d, e);
				HPush(&res, d, e);
				if (res.len > ef)
					HPop(&res);
			}
		}
	}

	n = res.len;
	memcpy(out, res.items, sizeof(HItem) * n);
	pfree(cand.items);
	pfree(res.items);
	return n;
}

/*
 * HNSW neighbor selection heuristic; cands must be sorted ascending
 */
static int
SelectNeighbors(GraphBuild * gb, HItem * cands, int ncands, int maxlen, int32 *out)
{
	int			nsel = 0;

	for (int i = 0; i < ncands && nsel < maxlen; i++)
	{
		bool		good = true;

		for (int j = 0; j < nsel; j++)
		{
			if (L2(VEC(gb, cands[i].id), VEC(gb, out[j]), gb->dim) < cands[i].dist)
			{
				good = false;
				break;
			}
		}
		if (good)
			out[nsel++] = cands[i].id;
	}
	return nsel;
}

/*
 * Add a reverse edge s -> q, pruning s's list with the heuristic if full
 */
static void
AddReverseEdge(GraphBuild * gb, int32 s, int32 q, int layer, HItem * scratch, int32 *selScratch)
{
	int			maxlen;
	int32	   *list = NeighborList(gb, s, layer, &maxlen);
	int			len = ListLength(list, maxlen);
	int			nsel;

	if (len < maxlen)
	{
		list[len] = q;
		return;
	}

	for (int j = 0; j < len; j++)
	{
		scratch[j].id = list[j];
		scratch[j].dist = L2(VEC(gb, s), VEC(gb, list[j]), gb->dim);
	}
	scratch[len].id = q;
	scratch[len].dist = L2(VEC(gb, s), VEC(gb, q), gb->dim);
	qsort(scratch, len + 1, sizeof(HItem), CompareHItems);

	nsel = SelectNeighbors(gb, scratch, len + 1, maxlen, selScratch);
	for (int j = 0; j < maxlen; j++)
		list[j] = j < nsel ? selScratch[j] : -1;
}

/*
 * Build the graph and serialize it; vecs is n x dim, row i is node i
 */
char *
Tier3BuildGraph(const float *vecs, int64 n, int dim, int m, int efConstruction, Size *bytes)
{
	GraphBuild	gb;
	double		ml = 1 / log(m);
	int64		nUpperLists = 0;
	int32		entry = -1;
	int			maxLevel = -1;
	int			wcap = Max(efConstruction, 2 * m) + 1;
	HItem	   *w = palloc(sizeof(HItem) * wcap);
	HItem	   *scratch = palloc(sizeof(HItem) * (2 * m + 1));
	HItem	   *eps = palloc(sizeof(HItem) * wcap);
	int32	   *sel = palloc(sizeof(int32) * 2 * m);
	int32	   *selScratch = palloc(sizeof(int32) * 2 * m);
	Tier3GraphHeader hdr;
	char	   *blob;

	if (n > PG_INT32_MAX)
		elog(ERROR, "tier3hnsw supports at most %d tuples", PG_INT32_MAX);

	MemSet(&gb, 0, sizeof(gb));
	gb.vecs = vecs;
	gb.dim = dim;
	gb.n = n;
	gb.m = m;
	gb.m0 = 2 * m;
	gb.efc = efConstruction;

	/* Draw all levels up front so upper lists can be laid out exactly */
	gb.levels = palloc_extended(Max(n, 1), MCXT_ALLOC_HUGE);
	gb.upperStart = palloc_extended(sizeof(int32) * Max(n, 1), MCXT_ALLOC_HUGE);
	for (int64 i = 0; i < n; i++)
	{
		double		u = pg_prng_double(&pg_global_prng_state);
		int			level = (int) floor(-log(Max(u, 1e-12)) * ml);

		level = Min(level, 255);
		gb.levels[i] = (uint8) level;
		gb.upperStart[i] = level > 0 ? (int32) nUpperLists : -1;
		nUpperLists += level;
	}

	hdr.entry = -1;
	hdr.maxLevel = -1;
	hdr.m = m;
	hdr.m0 = gb.m0;
	hdr.n = n;
	hdr.nUpperLists = nUpperLists;

	*bytes = TIER3_GRAPH_BYTES(&hdr);
	blob = palloc_extended(*bytes, MCXT_ALLOC_HUGE | MCXT_ALLOC_ZERO);
	gb.layer0 = (int32 *) (blob + TIER3_GRAPH_LAYER0_OFF(&hdr));
	gb.upper = (int32 *) (blob + TIER3_GRAPH_UPPER_OFF(&hdr));
	memset(gb.layer0, 0xFF, (Size) n * gb.m0 * sizeof(int32));
	memset(gb.upper, 0xFF, (Size) nUpperLists * m * sizeof(int32));
	gb.visited = palloc_extended(sizeof(uint32) * Max(n, 1), MCXT_ALLOC_HUGE | MCXT_ALLOC_ZERO);

	for (int64 i = 0; i < n; i++)
	{
		int32		q = (int32) i;
		const float *qv = VEC(&gb, q);
		int			level = gb.levels[q];
		HItem		ep;
		int			neps;

		if ((i & 1023) == 0)
			CHECK_FOR_INTERRUPTS();

		if (entry < 0)
		{
			entry = q;
			maxLevel = level;
			continue;
		}

		ep.id = entry;
		ep.dist = L2(qv, VEC(&gb, entry), dim);

		/* Greedy descent through layers above the node's level */
		for (int l = maxLevel; l > level; l--)
		{
			bool		changed = true;

			while (changed)
			{
				int			maxlen;
				int32	   *list = NeighborList(&gb, ep.id, l, &maxlen);

				changed = false;
				for (int j = 0; j < maxlen && list[j] >= 0; j++)
				{
					float		d = L2(qv, VEC(&gb, list[j]), dim);

					if (d < ep.dist)
					{
						ep.dist = d;
						ep.id = list[j];
						changed = true;
					}
				}
			}
		}

		eps[0] = ep;
		neps = 1;
		for (int l = Min(level, maxLevel); l >= 0; l--)
		{
			int			maxlen = l == 0 ? gb.m0 : m;
			int			nw = SearchLayerExact(&gb, qv, eps, neps, efConstruction, l, w);
			int			nsel;
			int			dummy;
			int32	   *list = NeighborList(&gb, q, l, &dummy);

			qsort(w, nw, sizeof(HItem), CompareHItems);
			nsel = SelectNeighbors(&gb, w, nw, maxlen, sel);
			for (int j = 0; j < nsel; j++)
			{
				list[j] = sel[j];
				AddReverseEdge(&gb, sel[j], q, l, scratch, selScratch);
			}

			/* Everything found seeds the next layer down */
			memcpy(eps, w, sizeof(HItem) * nw);
			neps = nw;
		}

		if (level > maxLevel)
		{
			maxLevel = level;
			entry = q;
		}
	}

	hdr.entry = entry;
	hdr.maxLevel = maxLevel;
	memcpy(blob, &hdr, sizeof(hdr));
	memcpy(blob + TIER3_GRAPH_LEVELS_OFF, gb.levels, n);
	memcpy(blob + TIER3_GRAPH_UPSTART_OFF(&hdr), gb.upperStart, (Size) n * sizeof(int32));

	pfree(gb.levels);
	pfree(gb.upperStart);
	pfree(gb.visited);
	pfree(w);
	pfree(eps);
	pfree(scratch);
	pfree(sel);
	pfree(selScratch);
	return blob;
}

/* ---------------------------------------------------------------------- */
/* Search                                                                 */
/* ---------------------------------------------------------------------- */

static inline float
AdcDistance(const uint8 *pq, int pqm, const float *table, int32 id)
{
	const uint8 *codes = pq + (Size) id * pqm;
	float		d = 0;

	for (int s = 0; s < pqm; s++)
		d += table[s * TIER3_KSUB + codes[s]];
	return d;
}

/*
 * Walk the graph with PQ distances; returns up to ef nearest node ids
 */
int
Tier3GraphSearch(const char *graph, const uint8 *pq, int pqm, const float *table,
				 int ef, Tier3Candidate * out)
{
	const Tier3GraphHeader *hdr = (const Tier3GraphHeader *) graph;
	const int32 *upperStart = (const int32 *) (graph + TIER3_GRAPH_UPSTART_OFF(hdr));
	const int32 *layer0 = (const int32 *) (graph + TIER3_GRAPH_LAYER0_OFF(hdr));
	const int32 *upper = (const int32 *) (graph + TIER3_GRAPH_UPPER_OFF(hdr));
	uint8	   *visited;
	HHeap		cand;
	HHeap		res;
	HItem		ep;
	int			n;

	if (hdr->n == 0 || hdr->entry < 0)
		return 0;

	ep.id = hdr->entry;
	ep.dist = AdcDistance(pq, pqm, table, ep.id);

	for (int l = hdr->maxLevel; l > 0; l--)
	{
		bool		changed = true;

		while (changed)
		{
			const int32 *list = upper + ((Size) upperStart[ep.id] + l - 1) * hdr->m;

			changed = false;
			for (int j = 0; j < hdr->m && list[j] >= 0; j++)
			{
				float		d = AdcDistance(pq, pqm, table, list[j]);

				if (d < ep.dist)
				{
					ep.dist = d;
					ep.id = list[j];
					changed = true;
				}
			}
		}
	}

	visited = palloc0((hdr->n + 7) / 8);
	HInit(&cand, Max(ef * 2, 64), false);
	HInit(&res, ef + 1, true);

	visited[ep.id >> 3] |= 1 << (ep.id & 7);
	HPush(&cand, ep.dist, ep.id);
	HPush(&res, ep.dist, ep.id);

	while (cand.len > 0)
	{
		HItem		c = HPop(&cand);
		const int32 *list = layer0 + (Size) c.id * hdr->m0;

		if (res.len >= ef && c.dist > res.items[0].dist)
			break;

		for (int j = 0; j < hdr->m0 && list[j] >= 0; j++)
		{
			int32		e = list[j];
			float		d;

			if (visited[e >> 3] & (1 << (e & 7)))
				continue;
			visited[e >> 3] |= 1 << (e & 7);

			d = AdcDistance(pq, pqm, table, e);
			if (res.len < ef || d < res.items[0].dist)
			{
				HPush(&cand, d, e);
				HPush(&res, d, e);
				if (res.len > ef)
					HPop(&res);
			}
		}
	}

	n = res.len;
	for (int i = 0; i < n; i++)
	{
		out[i].dist = res.items[i].dist;
		out[i].idx = res.items[i].id;
	}

	pfree(visited);
	pfree(cand.items);
	pfree(res.items);
	return n;
}
