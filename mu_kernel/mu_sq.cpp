#include "mu/mu.hpp"
#include "mu/vector.hpp"
#include "mu/vector/half.hpp"

// tier3 stage 2 (SQ refine) on the MU cores: squared L2 between a float
// query and uint8 SQ codes, x[d] = sq_min[d] + code[d] * sq_scale[d].
// Each task scores a contiguous slice of `per` candidates.
void sq_l2(const unsigned char* codes, const float* query, const float* sqMin, const float* sqScale,
           float* dist, int n, int dim, int per)
{
    int begin = mu::getTaskIdx() * per;
    int end = begin + per < n ? begin + per : n;
    for (int i = begin; i < end; i++)
    {
        const unsigned char* c = codes + (long)i * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            float diff = query[d] - (sqMin[d] + c[d] * sqScale[d]);
            s += diff * diff;
        }
        dist[i] = s;
    }
}

// Keep the k smallest (dist, id) pairs, sorted ascending, in ids/dists
static inline void topk_push(int* ids, float* dists, int* cnt, int k, int id, float d)
{
    if (*cnt == k && d >= dists[k - 1])
        return;
    int j = *cnt < k ? (*cnt)++ : k - 1;
    while (j > 0 && dists[j - 1] > d)
    {
        dists[j] = dists[j - 1];
        ids[j] = ids[j - 1];
        j--;
    }
    dists[j] = d;
    ids[j] = id;
}

// Stage 1, per task: PQ ADC over a slice of `per` codes using the query's
// lookup table lut[m][256]; the task's local top-alpha goes to its slot
// outIds/outDist[task * alpha ...] (padded with id -1).
void pq_topk(const unsigned char* pq, const float* lut, int* outIds, float* outDist, int n, int m, int per,
             int alpha)
{
    int task = mu::getTaskIdx();
    int begin = task * per;
    int end = begin + per < n ? begin + per : n;
    int* ids = outIds + task * alpha;
    float* dists = outDist + task * alpha;
    int cnt = 0;
    for (int i = begin; i < end; i++)
    {
        const unsigned char* c = pq + (long)i * m;
        float s = 0.0f;
        for (int j = 0; j < m; j++)
            s += lut[j * 256 + c[j]];
        topk_push(ids, dists, &cnt, alpha, i, s);
    }
    for (int j = cnt; j < alpha; j++)
    {
        ids[j] = -1;
        dists[j] = 3.4e38f;
    }
}

// Stage 1 merge + stage 2, one task: global top-alpha of the per-task lists,
// then SQ distance for those and the top-beta.
// Kernels take at most 9 arguments, so sqp packs query[dim] | sq_min[dim] |
// sq_scale[dim], and candIds/candDist carry two extra alpha-sized slots after
// the `total` candidates: the merge scratch, then the beta result.
void pq_merge_sq(int* candIds, float* candDist, const unsigned char* sq, const float* sqp, int total, int alpha,
                 int beta, int dim)
{
    const float *query = sqp, *sqMin = sqp + dim, *sqScale = sqp + 2 * dim;
    int* scratchIds = candIds + total;
    float* scratchDist = candDist + total;
    int* outIds = scratchIds + alpha;
    float* outDist = scratchDist + alpha;
    int cnt = 0;
    for (int i = 0; i < total; i++)
        if (candIds[i] >= 0)
            topk_push(scratchIds, scratchDist, &cnt, alpha, candIds[i], candDist[i]);
    int out = 0;
    for (int i = 0; i < cnt; i++)
    {
        const unsigned char* c = sq + (long)scratchIds[i] * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            float diff = query[d] - (sqMin[d] + c[d] * sqScale[d]);
            s += diff * diff;
        }
        topk_push(outIds, outDist, &out, beta, scratchIds[i], s);
    }
}

// Same as pq_merge_sq with tier3's SqRefine arithmetic:
// dist = sum_d w[d] * (qn[d] - code)^2, sqp = qn[dim] | w[dim]
void pq_merge_sq_tier3(int* candIds, float* candDist, const unsigned char* sq, const float* sqp, int total,
                       int alpha, int beta, int dim)
{
    const float *qn = sqp, *w = sqp + dim;
    int* scratchIds = candIds + total;
    float* scratchDist = candDist + total;
    int* outIds = scratchIds + alpha;
    float* outDist = scratchDist + alpha;
    int cnt = 0;
    for (int i = 0; i < total; i++)
        if (candIds[i] >= 0)
            topk_push(scratchIds, scratchDist, &cnt, alpha, candIds[i], candDist[i]);
    int out = 0;
    for (int i = 0; i < cnt; i++)
    {
        const unsigned char* c = sq + (long)scratchIds[i] * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            float diff = qn[d] - (float)c[d];
            s += w[d] * diff * diff;
        }
        topk_push(outIds, outDist, &out, beta, scratchIds[i], s);
    }
}

MU_KERNEL_ADD(sq_l2);
MU_KERNEL_ADD(pq_topk);
MU_KERNEL_ADD(pq_merge_sq);
MU_KERNEL_ADD(pq_merge_sq_tier3);

// Cycle-counter probe: cycles for `iters` dependent adds and for `iters`
// strided loads from device memory
void cycle_probe(unsigned long long* out, const unsigned char* mem, int iters)
{
    volatile int acc = 0;
    unsigned long long t0 = mu::getClockCycle();
    for (int i = 0; i < iters; i++)
        acc = acc + i;
    unsigned long long t1 = mu::getClockCycle();
    int s = 0;
    for (int i = 0; i < iters; i++)
        s += mem[(long)i * 4096];
    unsigned long long t2 = mu::getClockCycle();
    out[0] = t1 - t0;
    out[1] = t2 - t1;
    out[2] = s + acc;
}
MU_KERNEL_ADD(cycle_probe);

// Stage 1 for tier3ivf, per task: PQ ADC over the probed lists only.
// ranges holds nranges [from, to) id ranges (the probed lists, contiguous on
// the data pages); the tasks split their concatenation into slices of `per`
// ids. Local top-alpha goes to the task's slot as in pq_topk.
void pq_topk_ranges(const unsigned char* pq, const float* lut, const int* ranges, int* outIds, float* outDist,
                    int nranges, int m, int per, int alpha)
{
    int task = mu::getTaskIdx();
    int begin = task * per, end = begin + per;
    int* ids = outIds + task * alpha;
    float* dists = outDist + task * alpha;
    int cnt = 0;
    int pos = 0;  // position of the current range in the concatenation
    for (int r = 0; r < nranges && pos < end; r++)
    {
        int from = ranges[2 * r], len = ranges[2 * r + 1] - from;
        int lo = begin > pos ? begin - pos : 0;
        int hi = end - pos < len ? end - pos : len;
        for (int k = lo; k < hi; k++)
        {
            int i = from + k;
            const unsigned char* c = pq + (long)i * m;
            float s = 0.0f;
            for (int j = 0; j < m; j++)
                s += lut[j * 256 + c[j]];
            topk_push(ids, dists, &cnt, alpha, i, s);
        }
        pos += len;
    }
    for (int j = cnt; j < alpha; j++)
    {
        ids[j] = -1;
        dists[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(pq_topk_ranges);

// tier3 design, stage 2 only: the host ran stage 1 (PQ in DRAM) and wrote the
// alpha candidate ids; each task scores ids[task*per ..) against the SQ codes
// in device memory and keeps its local top-k, k = min(beta, per), in slot
// out[task*k ..) (padded with id -1). sq_merge then picks the global top-beta.
void sq_refine_par(const int* ids, const unsigned char* sq, const float* sqp, int* outIds, float* outDist,
                   int alpha, int beta, int dim, int per)
{
    const float *qn = sqp, *w = sqp + dim;
    int task = mu::getTaskIdx();
    int k = per < beta ? per : beta;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int* oi = outIds + task * k;
    float* od = outDist + task * k;
    int cnt = 0;
    for (int i = begin; i < end; i++)
    {
        const unsigned char* c = sq + (long)ids[i] * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            float diff = qn[d] - (float)c[d];
            s += w[d] * diff * diff;
        }
        topk_push(oi, od, &cnt, k, ids[i], s);
    }
    for (int j = cnt; j < k; j++)
    {
        oi[j] = -1;
        od[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(sq_refine_par);

// One task: global top-beta of the n slot entries, written after them
void sq_merge(int* outIds, float* outDist, int n, int beta)
{
    int* ri = outIds + n;
    float* rd = outDist + n;
    int cnt = 0;
    for (int i = 0; i < n; i++)
        if (outIds[i] >= 0)
            topk_push(ri, rd, &cnt, beta, outIds[i], outDist[i]);
}
MU_KERNEL_ADD(sq_merge);

// Expanded SQ distance, same ranking as sq_refine_par:
//   sum_d w_d (qn_d - c_d)^2 = norm[id] - sum_d t_d c_d + const(query),
//   norm[id] = sum_d w_d c_d^2 (per row, precomputed when the codes are loaded),
//   t_d = 2 w_d qn_d (per query, from the host). bp = beta << 16 | per.
// sq_refine_fdot: float dot product.
void sq_refine_fdot(const int* ids, const unsigned char* sq, const float* norm, const float* t, int* outIds,
                    float* outDist, int alpha, int dim, int bp)
{
    int beta = bp >> 16, per = bp & 0xffff;
    int task = mu::getTaskIdx();
    int k = per < beta ? per : beta;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int* oi = outIds + task * k;
    float* od = outDist + task * k;
    int cnt = 0;
    for (int i = begin; i < end; i++)
    {
        const unsigned char* c = sq + (long)ids[i] * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; d++)
            s += t[d] * (float)c[d];
        topk_push(oi, od, &cnt, k, ids[i], norm[ids[i]] - s);
    }
    for (int j = cnt; j < k; j++)
    {
        oi[j] = -1;
        od[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(sq_refine_fdot);

// sq_refine_int: integer dot product, VNNI style. tq[0] holds the float scale
// st, tq[1..] the int16 query T_d ~= t_d / st (host keeps |T| * 255 * dim < 2^31).
void sq_refine_int(const int* ids, const unsigned char* sq, const float* norm, const int* tq, int* outIds,
                   float* outDist, int alpha, int dim, int bp)
{
    int beta = bp >> 16, per = bp & 0xffff;
    float st;
    __builtin_memcpy(&st, tq, sizeof(float));
    const short* T = (const short*)(tq + 1);
    int task = mu::getTaskIdx();
    int k = per < beta ? per : beta;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int* oi = outIds + task * k;
    float* od = outDist + task * k;
    int cnt = 0;
    for (int i = begin; i < end; i++)
    {
        const unsigned char* c = sq + (long)ids[i] * dim;
        int s = 0;
        for (int d = 0; d < dim; d++)
            s += (int)T[d] * (int)c[d];
        topk_push(oi, od, &cnt, k, ids[i], norm[ids[i]] - st * (float)s);
    }
    for (int j = cnt; j < k; j++)
    {
        oi[j] = -1;
        od[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(sq_refine_int);

// sq_refine_swar: the int16 dot product two dims per 64-bit multiply (SWAR,
// a scalar stand-in for VNNI). With U_d = T_d + 32768 (unsigned 16 bit) and
// a code word W of 8 bytes c0..c7, p = (W >> 8r) & 0x000000FF000000FF holds
// (c_r, c_{r+4}) in the two 32-bit halves; P = U_{r+4} | U_r << 32 (host
// packed), so the high half of p * P is c_r U_r + c_{r+4} U_{r+4}. The low
// halves (< 2^24 each) never carry into the high half for dim <= 256.
// dot = high(sum) - 32768 * sum_d c_d. nc[2 id] = norm (float bits),
// nc[2 id + 1] = sum_d c_d. pk[0] = st (float bits), packed pairs from pk + 1.
// Requires dim % 8 == 0 and 8-byte aligned rows.
void sq_refine_swar(const int* ids, const unsigned char* sq, const int* nc, const unsigned long* pk, int* outIds,
                    float* outDist, int alpha, int dim, int bp)
{
    int beta = bp >> 16, per = bp & 0xffff;
    float st;
    __builtin_memcpy(&st, pk, sizeof(float));
    const unsigned long* P = pk + 1;
    const unsigned long M = 0x000000FF000000FFUL;
    int task = mu::getTaskIdx();
    int k = per < beta ? per : beta;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int* oi = outIds + task * k;
    float* od = outDist + task * k;
    int cnt = 0;
    int words = dim >> 3;
    for (int i = begin; i < end; i++)
    {
        int id = ids[i];
        const unsigned long* c = (const unsigned long*)(sq + (long)id * dim);
        const unsigned long* p = P;
        unsigned long acc = 0;
        for (int j = 0; j < words; j++, p += 4)
        {
            unsigned long w = c[j];
            acc += (w & M) * p[0];
            acc += ((w >> 8) & M) * p[1];
            acc += ((w >> 16) & M) * p[2];
            acc += ((w >> 24) & M) * p[3];
        }
        float nrm;
        __builtin_memcpy(&nrm, &nc[2 * id], sizeof(float));
        long dot = (long)(acc >> 32) - 32768L * nc[2 * id + 1];
        topk_push(oi, od, &cnt, k, id, nrm - st * (float)dot);
    }
    for (int j = cnt; j < k; j++)
    {
        oi[j] = -1;
        od[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(sq_refine_swar);

// sq_refine_swar_tm: sq_refine_swar with the merge fused in as a two-level
// tree, so no separate sq_merge launch. Entries are packed 64-bit
// (float distance bits << 32 | id). Layout of `slot` (64-byte aligned):
//   task t's local top-k at slot + t*ks (ks = k rounded up to 8: own cache lines),
//   group g's top-beta at slot + tasks*ks + g*bs (bs = beta rounded up to 8),
//   final top-beta at slot + tasks*ks + ngroups*bs.
// Each task flushes its lines and atomically bumps its group counter; the last
// task of a group merges the group and bumps the top counter; the last group
// merger writes the final result. ctr[16*g] = group counters, ctr[16*ngroups] =
// top counter (host zeroes them per query). pk[0] = st (low 32) | group size (high 32).
static inline unsigned long pack_entry(int id, float d)
{
    unsigned int b;
    __builtin_memcpy(&b, &d, 4);
    return (unsigned long)b << 32 | (unsigned int)id;
}

static inline void merge_entries(const unsigned long* e, int cnt_in, int* ri, float* rd, int* cnt, int beta)
{
    for (int i = 0; i < cnt_in; i++)
    {
        unsigned long v = e[i];
        int id = (int)(unsigned int)v;
        if (id < 0)
            continue;
        unsigned int b = (unsigned int)(v >> 32);
        float d;
        __builtin_memcpy(&d, &b, 4);
        topk_push(ri, rd, cnt, beta, id, d);
    }
}

static inline void store_entries(unsigned long* dst, const int* ri, const float* rd, int cnt, int n)
{
    for (int j = 0; j < n; j++)
        dst[j] = j < cnt ? pack_entry(ri[j], rd[j]) : pack_entry(-1, 3.4e38f);
}

void sq_refine_swar_tm(const int* ids, const unsigned char* sq, const int* nc, const unsigned long* pk,
                       unsigned long* slot, int* ctr, int alpha, int dim, int bp)
{
    int beta = bp >> 16, per = bp & 0xffff;
    float st;
    __builtin_memcpy(&st, pk, sizeof(float));
    int gsize = (int)(pk[0] >> 32);
    const unsigned long* P = pk + 1;
    const unsigned long M = 0x000000FF000000FFUL;
    int task = mu::getTaskIdx();
    int tasks = (int)mu::getTaskCount();
    int k = per < beta ? per : beta;
    int ks = (k + 7) & ~7, bs = (beta + 7) & ~7;
    int ngroups = (tasks + gsize - 1) / gsize;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int li[64];
    float ld[64];
    int cnt = 0;
    int words = dim >> 3;
    for (int i = begin; i < end; i++)
    {
        int id = ids[i];
        const unsigned long* c = (const unsigned long*)(sq + (long)id * dim);
        const unsigned long* p = P;
        unsigned long acc = 0;
        for (int j = 0; j < words; j++, p += 4)
        {
            unsigned long w = c[j];
            acc += (w & M) * p[0];
            acc += ((w >> 8) & M) * p[1];
            acc += ((w >> 16) & M) * p[2];
            acc += ((w >> 24) & M) * p[3];
        }
        float nrm;
        __builtin_memcpy(&nrm, &nc[2 * id], sizeof(float));
        long dot = (long)(acc >> 32) - 32768L * nc[2 * id + 1];
        topk_push(li, ld, &cnt, k, id, nrm - st * (float)dot);
    }
    unsigned long* mine = slot + (long)task * ks;
    store_entries(mine, li, ld, cnt, ks);
    mu::flushCache(mine, ks * 8);

    int g = task / gsize;
    int gfirst = g * gsize;
    int gn = tasks - gfirst < gsize ? tasks - gfirst : gsize;
    if (mu::atomicAdd(&ctr[16 * g], 1) != gn - 1)
        return;
    // last task of group g: merge its members
    cnt = 0;
    merge_entries(slot + (long)gfirst * ks, gn * ks, li, ld, &cnt, beta);
    unsigned long* gres = slot + (long)tasks * ks + (long)g * bs;
    store_entries(gres, li, ld, cnt, bs);
    mu::flushCache(gres, bs * 8);
    if (mu::atomicAdd(&ctr[16 * ngroups], 1) != ngroups - 1)
        return;
    // last group merger: final top-beta
    cnt = 0;
    merge_entries(slot + (long)tasks * ks, ngroups * bs, li, ld, &cnt, beta);
    unsigned long* fin = slot + (long)tasks * ks + (long)ngroups * bs;
    store_entries(fin, li, ld, cnt, beta);
    mu::flushCache(fin, bs * 8);
}
MU_KERNEL_ADD(sq_refine_swar_tm);


// ---------------------------------------------------------------------------
// Kernels for the real MX1 bring-up (2026-11-22).

// sq_refine_swar_pf: sq_refine_swar plus software prefetch. While row i is
// scored, the SQ row and the norm/csum word of candidate i + PF are requested
// with mu::prefetch (64..512 bytes per call), so the in-order core does not
// stall a full DRAM round trip on every row. Same arguments and output as
// sq_refine_swar.
void sq_refine_swar_pf(const int* ids, const unsigned char* sq, const int* nc, const unsigned long* pk, int* outIds,
                       float* outDist, int alpha, int dim, int bp)
{
    const int PF = 2;
    int beta = bp >> 16, per = bp & 0xffff;
    float st;
    __builtin_memcpy(&st, pk, sizeof(float));
    const unsigned long* P = pk + 1;
    const unsigned long M = 0x000000FF000000FFUL;
    int task = mu::getTaskIdx();
    int k = per < beta ? per : beta;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int* oi = outIds + task * k;
    float* od = outDist + task * k;
    int cnt = 0;
    int words = dim >> 3;
    unsigned long rowBytes = dim < 64 ? 64 : (dim > 512 ? 512 : dim);
    for (int j = begin; j < end && j < begin + PF; j++)
    {
        mu::prefetch(sq + (long)ids[j] * dim, rowBytes);
        mu::prefetch(&nc[2 * ids[j]], 64);
    }
    for (int i = begin; i < end; i++)
    {
        if (i + PF < end)
        {
            mu::prefetch(sq + (long)ids[i + PF] * dim, rowBytes);
            mu::prefetch(&nc[2 * ids[i + PF]], 64);
        }
        int id = ids[i];
        const unsigned long* c = (const unsigned long*)(sq + (long)id * dim);
        const unsigned long* p = P;
        unsigned long acc = 0;
        for (int j = 0; j < words; j++, p += 4)
        {
            unsigned long w = c[j];
            acc += (w & M) * p[0];
            acc += ((w >> 8) & M) * p[1];
            acc += ((w >> 16) & M) * p[2];
            acc += ((w >> 24) & M) * p[3];
        }
        float nrm;
        __builtin_memcpy(&nrm, &nc[2 * id], sizeof(float));
        long dot = (long)(acc >> 32) - 32768L * nc[2 * id + 1];
        topk_push(oi, od, &cnt, k, id, nrm - st * (float)dot);
    }
    for (int j = cnt; j < k; j++)
    {
        oi[j] = -1;
        od[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(sq_refine_swar_pf);

// sq_refine_vpe: stage 2 on the vector engine (mu::vector::dotProduct, FP16
// inputs, FP32 result). The host keeps a second copy of the SQ tier as the
// dequantized rows x_d = sq_min_d + sq_scale_d * c_d in FP16 (xh, dim halves
// per row) plus xnorm[id] = sum_d x_d^2, and passes the query in FP16 (qh):
//   dist = |x|^2 - 2 q.x   (= |q - x|^2 - |q|^2, same order)
// A dotProduct error marks the row with dist = -1e30 so the host can detect it.
void sq_refine_vpe(const int* ids, const half_float::half* xh, const float* xnorm, const half_float::half* qh,
                   int* outIds, float* outDist, int alpha, int dim, int bp)
{
    int beta = bp >> 16, per = bp & 0xffff;
    int task = mu::getTaskIdx();
    int k = per < beta ? per : beta;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int* oi = outIds + task * k;
    float* od = outDist + task * k;
    int cnt = 0;
    for (int i = begin; i < end; i++)
    {
        int id = ids[i];
        float dot = 0.0f;
        mu::vector::VdmaError e = mu::vector::dotProduct(qh, xh + (long)id * dim, &dot, (uint64_t)dim);
        float d = e.isSuccessful() ? xnorm[id] - 2.0f * dot : -1e30f;
        topk_push(oi, od, &cnt, k, id, d);
    }
    for (int j = cnt; j < k; j++)
    {
        oi[j] = -1;
        od[j] = 3.4e38f;
    }
}
MU_KERNEL_ADD(sq_refine_vpe);

// mu_nop: does nothing but touch its argument, for launch/synchronize latency.
void mu_nop(int* out)
{
    if (out && mu::getTaskIdx() == 0)
        out[0] = (int)mu::getTaskCount();
}
MU_KERNEL_ADD(mu_nop);

// mu_clock: per-task cycle counter around a fixed busy loop, to check the MU
// clock against host wall time on the real device (out[2 * task] = cycles,
// out[2 * task + 1] = loop result so the loop is not optimized away).
void mu_clock(unsigned long* out, int iters)
{
    int task = mu::getTaskIdx();
    unsigned long t0 = mu::getClockCycle();
    unsigned long x = (unsigned long)task;
    for (int i = 0; i < iters; i++)
        x = x * 6364136223846793005UL + 1442695040888963407UL;
    unsigned long t1 = mu::getClockCycle();
    out[2 * task] = t1 - t0;
    out[2 * task + 1] = x;
}
MU_KERNEL_ADD(mu_clock);

// sq_refine_par_tm (2026-11-25): float distance of sq_refine_par,
// sum_d w_d (qn_d - c_d)^2 with sqp = [qn | w], plus the two-level tree merge
// of sq_refine_swar_tm (same slot / counter layout, no separate sq_merge
// launch). The group size comes as the 9th argument instead of being packed
// into pk. Tasks of a group wait on each other through the counter, so the
// host must run it with batch size 1.
void sq_refine_par_tm(const int* ids, const unsigned char* sq, const float* sqp, unsigned long* slot, int* ctr,
                      int alpha, int dim, int bp, int gsize)
{
    const float *qn = sqp, *w = sqp + dim;
    int beta = bp >> 16, per = bp & 0xffff;
    int task = mu::getTaskIdx();
    int tasks = (int)mu::getTaskCount();
    int k = per < beta ? per : beta;
    int ks = (k + 7) & ~7, bs = (beta + 7) & ~7;
    int ngroups = (tasks + gsize - 1) / gsize;
    int begin = task * per;
    int end = begin + per < alpha ? begin + per : alpha;
    int li[64];
    float ld[64];
    int cnt = 0;
    for (int i = begin; i < end; i++)
    {
        const unsigned char* c = sq + (long)ids[i] * dim;
        float s = 0.0f;
        for (int d = 0; d < dim; d++)
        {
            float diff = qn[d] - (float)c[d];
            s += w[d] * diff * diff;
        }
        topk_push(li, ld, &cnt, k, ids[i], s);
    }
    unsigned long* mine = slot + (long)task * ks;
    store_entries(mine, li, ld, cnt, ks);
    mu::flushCache(mine, ks * 8);

    int g = task / gsize;
    int gfirst = g * gsize;
    int gn = tasks - gfirst < gsize ? tasks - gfirst : gsize;
    if (mu::atomicAdd(&ctr[16 * g], 1) != gn - 1)
        return;
    cnt = 0;
    merge_entries(slot + (long)gfirst * ks, gn * ks, li, ld, &cnt, beta);
    unsigned long* gres = slot + (long)tasks * ks + (long)g * bs;
    store_entries(gres, li, ld, cnt, bs);
    mu::flushCache(gres, bs * 8);
    if (mu::atomicAdd(&ctr[16 * ngroups], 1) != ngroups - 1)
        return;
    cnt = 0;
    merge_entries(slot + (long)tasks * ks, ngroups * bs, li, ld, &cnt, beta);
    unsigned long* fin = slot + (long)tasks * ks + (long)ngroups * bs;
    store_entries(fin, li, ld, cnt, beta);
    mu::flushCache(fin, bs * 8);
}
MU_KERNEL_ADD(sq_refine_par_tm);
