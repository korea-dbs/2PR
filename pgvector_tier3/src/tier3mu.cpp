/*
 * tier3 stage 2 on the XCENA MX1 MUs (built only with make TIER3_MU=1)
 *
 * The backend keeps its own pxl context, created on first use (after the
 * fork, so the runtime threads belong to this process). On first use, and
 * whenever the loaded index changes, the SQ codes are copied from the tier3
 * CXL region into device memory together with the per-row terms the
 * expanded kernels need (norm = sum_d w_d c_d^2, csum = sum_d c_d). The VPE
 * mode keeps its own FP16 copy of the dequantized rows (built on first use).
 *
 * Per query the host writes the candidate row ids and the query parameters,
 * flushes them to the device (pxl::flushHostCache: required on hosts without
 * CXL Back-Invalidate, and it also bounds the copy on copying backends), runs
 * the refine kernel on TASKS tasks (each keeps its local top-k), then sq_merge
 * on one task, and reads back the global top beta:
 *
 *   mode 1 (par)    : sq_refine_par, float sum_d w_d (qn_d - c_d)^2
 *   mode 2 (swar)   : sq_refine_swar, norm - st * sum_d T_d c_d, int16 T,
 *                     two dims per 64-bit multiply (dim % 8 == 0, <= 256)
 *   mode 3 (swar_pf): swar + mu::prefetch of the next candidate rows
 *   mode 4 (vpe)    : sq_refine_vpe, mu::vector::dotProduct on FP16 rows,
 *                     dist = |x|^2 - 2 q.x
 *   mode 5 (swar_tm): sq_refine_swar_tm, swar with the merge fused in as a
 *                     two-level tree (groups of tier3.mu_group tasks, the
 *                     last arrival of a group merges it, the last group merger
 *                     writes the final top beta): one launch, no sq_merge.
 *                     Tasks wait on atomic counters, so batch is forced to 1.
 *
 * Launch shape (SDK docs, Kernel Execution): a Map dispatches
 * ceil(tasks / batchSize) packets and the default batchSize is 16, so the
 * batch size is set explicitly (tier3.mu_batch, default 1 = one task per MU
 * core) and read back, as map.hpp asks.
 *
 * Nothing here includes Postgres headers or lets a C++ exception escape: the
 * C entry point returns -1 with a message and the caller raises the error.
 */
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <time.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <pthread.h>

#include "pxl/pxl.hpp"
#include <xpti/xpti.hpp>

extern "C" {

/* Mirrors Tier3Candidate, Tier3MuConfig and Tier3MuTimes in tier3.h */
typedef struct MuCandidate
{
	float		dist;
	int64_t		idx;
} MuCandidate;

typedef struct MuConfig
{
	int			mode;
	const char *kernelPath;
	int			tasks;
	int			batch;
	int			subs;
	int			spread;
	int			registerStatic;
	const char *profDir;
	int			group;
} MuConfig;

typedef struct MuTimes
{
	double		prepUs;
	double		refineUs;
	double		mergeUs;
	double		readUs;
} MuTimes;

int Tier3MuRefine(const MuConfig *cfg, uint64_t key, const uint8_t *sq, int64_t n, int dim,
				  const float *sqMin, const float *sqScale, const float *q,
				  const MuCandidate *cands, int ncands, int beta,
				  MuCandidate *out, MuTimes *times, char *notice, int noticelen,
				  char *err, int errlen);
}

namespace
{

/*
 * Instruction-count markers (env TIER3_WAIT_MARKERS=1): syscall(5002) before
 * and syscall(5003) after each synchronize(), so an external single-step
 * tracer can skip the host's wait for the MU (its length depends on device
 * speed, not on the work). Both fail harmlessly with ENOSYS.
 */
inline bool
markersOn()
{
	static int	enabled = -1;

	if (enabled < 0)
		enabled = getenv("TIER3_WAIT_MARKERS") ? 1 : 0;
	return enabled == 1;
}

inline void
waitMark(bool begin)
{
	if (markersOn())
		(void) syscall(begin ? 5002 : 5003);
}

/*
 * syscall(5004) before and syscall(5005) after each Map::execute(), same gate:
 * lets the tracer count the launch path (input registration / host-cache
 * sync of registered buffers) apart from the rest of stage 2, or skip it.
 */
inline void
execMark(bool begin)
{
	if (markersOn())
		(void) syscall(begin ? 5004 : 5005);
}

const int NMODES = 7;
const int MODE_TM = 5;
const int MODE_PTM = 6;	/* par_tm: float distance (sq_refine_par) + the same tree merge */
inline bool isTree(int m) { return m == MODE_TM || m == MODE_PTM; }
const char *const refineName[NMODES] = {nullptr, "sq_refine_par", "sq_refine_swar", "sq_refine_swar_pf",
										"sq_refine_vpe", "sq_refine_swar_tm", "sq_refine_par_tm"};
const char *const modeName[NMODES] = {"off", "par", "swar", "swar_pf", "vpe", "swar_tm", "par_tm"};

struct MapShape
{
	int			tasks = 0;
	int			batch = 0;
	int			spread = -1;
	int			registerStatic = -1;
	int			group = 0;
	bool operator==(const MapShape &o) const
	{
		return tasks == o.tasks && batch == o.batch && spread == o.spread && registerStatic == o.registerStatic &&
			group == o.group;
	}
};

struct MuState
{
	pxl::Context *ctx = nullptr;
	pxl::Module *module = nullptr;
	pxl::Job	*job = nullptr;
	std::string kernelPath;
	int			subs = -1;
	bool		announced = false;

	/* resident copy of the index */
	uint64_t	key = 0;
	int64_t		n = 0;
	int			dim = 0;
	uint8_t    *sq = nullptr;
	int		   *nc = nullptr;		/* [2 * id] = norm (float bits), [2 * id + 1] = csum */
	uint16_t   *xh = nullptr;		/* vpe: FP16 dequantized rows */
	float	   *xnorm = nullptr;	/* vpe: |x|^2 */
	uint64_t	vpeKey = 0;

	/* per-query buffers, grown on demand */
	int		   *ids = nullptr;
	int			idsCap = 0;
	float	   *sqp = nullptr;		/* par: qn[dim], w[dim] */
	unsigned long *pk = nullptr;	/* swar: st, packed U pairs */
	uint16_t   *qh = nullptr;		/* vpe: FP16 query */
	int		   *oIds = nullptr;
	float	   *oDist = nullptr;
	int			outCap = 0;
	unsigned long *slot = nullptr;	/* swar_tm: packed (dist bits << 32 | id) */
	int			slotCap = 0;
	int		   *ctr = nullptr;		/* swar_tm: group counters, 16 ints apart */
	int			ctrCap = 0;

	/* maps per mode, rebuilt when their shape or the buffers change */
	pxl::Map   *refine[NMODES] = {};
	pxl::Map   *merge[NMODES] = {};
	MapShape	shape[NMODES];
	bool		profiling[NMODES] = {};
	long		queries = 0;
	int			tmGroup = 0;
};

MuState S;

double
nowUs()
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* Keep Postgres signals off the pxl runtime threads: they inherit this mask */
struct SignalBlock
{
	sigset_t	old;
	SignalBlock()
	{
		sigset_t	all;

		sigfillset(&all);
		pthread_sigmask(SIG_BLOCK, &all, &old);
	}
	~SignalBlock() { pthread_sigmask(SIG_SETMASK, &old, nullptr); }
};

int
fail(char *err, int errlen, const std::string &msg)
{
	snprintf(err, errlen, "%s", msg.c_str());
	return -1;
}

/* IEEE 754 binary16 from float, round to nearest even */
uint16_t
toHalf(float f)
{
	uint32_t	x;

	memcpy(&x, &f, 4);
	uint32_t	sign = (x >> 16) & 0x8000;
	int32_t		e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
	uint32_t	m = x & 0x7fffff;

	if (((x >> 23) & 0xff) == 0xff)
		return (uint16_t) (sign | 0x7c00 | (m ? 0x200 : 0));
	if (e >= 31)
		return (uint16_t) (sign | 0x7c00);
	if (e <= 0)
	{
		if (e < -10)
			return (uint16_t) sign;
		m |= 0x800000;
		int			shift = 14 - e;
		uint32_t	h = m >> shift;
		uint32_t	rem = m & ((1u << shift) - 1);
		uint32_t	half = 1u << (shift - 1);

		if (rem > half || (rem == half && (h & 1)))
			h++;
		return (uint16_t) (sign | h);
	}
	uint32_t	h = ((uint32_t) e << 10) | (m >> 13);
	uint32_t	rem = m & 0x1fff;

	if (rem > 0x1000 || (rem == 0x1000 && (h & 1)))
		h++;					/* may carry into the exponent: still correct */
	return (uint16_t) (sign | h);
}

float
fromHalf(uint16_t h)
{
	uint32_t	sign = (uint32_t) (h & 0x8000) << 16;
	uint32_t	e = (h >> 10) & 0x1f;
	uint32_t	m = h & 0x3ff;
	uint32_t	x;

	if (e == 0)
	{
		if (m == 0)
			x = sign;
		else
		{
			e = 127 - 15 + 1;
			while (!(m & 0x400))
			{
				m <<= 1;
				e--;
			}
			x = sign | (e << 23) | ((m & 0x3ff) << 13);
		}
	}
	else if (e == 31)
		x = sign | 0x7f800000 | (m << 13);
	else
		x = sign | ((e - 15 + 127) << 23) | (m << 13);
	float		f;

	memcpy(&f, &x, 4);
	return f;
}

void
invalidateMaps()
{
	for (int m = 1; m < NMODES; m++)
		S.shape[m] = MapShape();
}

void
destroyMaps()
{
	for (int m = 1; m < NMODES; m++)
	{
		if (S.refine[m])
			S.job->destroyMap(S.refine[m]);
		if (S.merge[m])
			S.job->destroyMap(S.merge[m]);
		S.refine[m] = S.merge[m] = nullptr;
		S.profiling[m] = false;
	}
	invalidateMaps();
}

void
freeIndex()
{
	for (void *p : {(void *) S.sq, (void *) S.nc, (void *) S.xh, (void *) S.xnorm})
		if (p)
			S.ctx->memFree(p);
	S.sq = nullptr;
	S.nc = nullptr;
	S.xh = nullptr;
	S.xnorm = nullptr;
	S.key = S.vpeKey = 0;
}

void
announce(char *notice, int noticelen)
{
	uint64_t	subs = 0,
				cl = 0,
				mu = 0,
				cap = 0,
				im = 0;

	S.ctx->getAttribute(pxl::DeviceAttr::TotalSubCount, subs);
	S.ctx->getAttribute(pxl::DeviceAttr::NumClusterPerSub, cl);
	S.ctx->getAttribute(pxl::DeviceAttr::NumMuCorePerCluster, mu);
	S.ctx->getAttribute(pxl::DeviceAttr::CxlMemoryCapacity, cap);
	S.ctx->getAttribute(pxl::DeviceAttr::InfiniteMemory, im);
	snprintf(notice, noticelen,
			 "tier3 MU: device %u, subs %llu x clusters %llu x MU cores %llu, job subs %u (available %u), "
			 "CXL memory %llu MB, InfiniteMemory %llu, SQ copy device-resident %d",
			 S.ctx->deviceId(), (unsigned long long) subs, (unsigned long long) cl, (unsigned long long) mu,
			 (unsigned) S.job->subIdList().size(), S.ctx->availableSubCount(),
			 (unsigned long long) (cap >> 20), (unsigned long long) im,
			 S.sq ? (int) pxl::isDeviceMemory(S.sq) : -1);
	S.announced = true;
}

bool
ensureContext(const MuConfig *cfg, char *err, int errlen)
{
	if (S.ctx && S.kernelPath != cfg->kernelPath)
	{
		fail(err, errlen, "tier3.mu_kernel cannot change within a session");
		return false;
	}
	if (S.ctx && S.subs == cfg->subs)
		return true;

	SignalBlock sb;

	if (!S.ctx)
	{
		S.ctx = pxl::createContext(0);
		if (!S.ctx)
		{
			fail(err, errlen, "pxl::createContext(0) failed");
			return false;
		}
		S.module = pxl::createModule(cfg->kernelPath);
		if (!S.module)
		{
			fail(err, errlen, std::string("cannot load MU kernels from ") + cfg->kernelPath);
			return false;
		}
		S.kernelPath = cfg->kernelPath;
	}
	if (S.job)
	{
		/* tier3.mu_subs changed: new Job, new Maps; device memory stays */
		destroyMaps();
		S.ctx->destroyJob(S.job);
		S.job = nullptr;
	}
	S.job = cfg->subs > 0 ? S.ctx->createJob((uint32_t) cfg->subs) : S.ctx->createJob();
	if (!S.job || S.job->load(S.module) != pxl::Result::Success)
	{
		fail(err, errlen, "cannot create a Job (tier3.mu_subs = " + std::to_string(cfg->subs) +
			 ") or load the MU kernel module into it");
		return false;
	}
	S.subs = cfg->subs;
	S.announced = false;
	return true;
}

/* Copy SQ codes + per-row terms into device memory */
bool
ensureIndex(uint64_t key, const uint8_t *sq, int64_t n, int dim, const float *sqScale,
			char *err, int errlen)
{
	if (S.sq && S.key == key && S.n == n && S.dim == dim)
		return true;

	freeIndex();
	S.sq = (uint8_t *) S.ctx->memAlloc((size_t) n * dim);
	S.nc = (int *) S.ctx->memAlloc((size_t) n * 2 * sizeof(int));
	if (!S.sq || !S.nc)
	{
		freeIndex();
		fail(err, errlen, "device memory allocation for the SQ codes failed");
		return false;
	}
	memcpy(S.sq, sq, (size_t) n * dim);

	float	   *w = new float[dim];

	for (int d = 0; d < dim; d++)
		w[d] = sqScale[d] * sqScale[d];
	for (int64_t i = 0; i < n; i++)
	{
		const uint8_t *c = sq + (size_t) i * dim;
		float		nn = 0;
		int			cs = 0;

		for (int d = 0; d < dim; d++)
		{
			nn += w[d] * (float) c[d] * (float) c[d];
			cs += c[d];
		}
		memcpy(&S.nc[2 * i], &nn, sizeof(float));
		S.nc[2 * i + 1] = cs;
	}
	delete[] w;
	pxl::flushHostCache(S.sq, (size_t) n * dim);
	pxl::flushHostCache(S.nc, (size_t) n * 2 * sizeof(int));

	S.key = key;
	S.n = n;
	S.dim = dim;
	invalidateMaps();			/* maps carry the buffers as inputs */
	return true;
}

/* vpe: FP16 dequantized rows + |x|^2, built on first use */
bool
ensureVpeIndex(const uint8_t *sq, const float *sqMin, const float *sqScale, char *err, int errlen)
{
	if (S.xh && S.vpeKey == S.key)
		return true;
	if (S.xh)
		S.ctx->memFree(S.xh);
	if (S.xnorm)
		S.ctx->memFree(S.xnorm);
	S.xh = (uint16_t *) S.ctx->memAlloc((size_t) S.n * S.dim * sizeof(uint16_t));
	S.xnorm = (float *) S.ctx->memAlloc((size_t) S.n * sizeof(float));
	if (!S.xh || !S.xnorm)
		return fail(err, errlen, "device memory allocation for the FP16 rows failed"), false;
	for (int64_t i = 0; i < S.n; i++)
	{
		const uint8_t *c = sq + (size_t) i * S.dim;
		uint16_t   *x = S.xh + (size_t) i * S.dim;
		float		nn = 0;

		for (int d = 0; d < S.dim; d++)
		{
			x[d] = toHalf(sqMin[d] + sqScale[d] * (float) c[d]);
			float		v = fromHalf(x[d]);

			nn += v * v;
		}
		S.xnorm[i] = nn;
	}
	pxl::flushHostCache(S.xh, (size_t) S.n * S.dim * sizeof(uint16_t));
	pxl::flushHostCache(S.xnorm, (size_t) S.n * sizeof(float));
	S.vpeKey = S.key;
	S.shape[4] = MapShape();
	return true;
}

template <typename T>
bool
grow(T *&p, int &cap, int need)
{
	if (p && cap >= need)
		return true;
	if (p)
		S.ctx->memFree(p);
	p = (T *) S.ctx->memAlloc((size_t) need * sizeof(T));
	cap = p ? need : 0;
	return p != nullptr;
}

bool
ensureBuffers(int ncands, int slots, int beta, int dim, char *err, int errlen)
{
	int			outNeed = slots + beta;
	bool		changed = false;

	if (!S.ids || S.idsCap < ncands)
	{
		changed = true;
		if (!grow(S.ids, S.idsCap, ncands))
			return fail(err, errlen, "device allocation (ids) failed"), false;
	}
	if (!S.sqp)
	{
		changed = true;
		S.sqp = (float *) S.ctx->memAlloc(2 * (size_t) dim * sizeof(float));
		S.pk = (unsigned long *) S.ctx->memAlloc((1 + (size_t) dim / 2) * sizeof(unsigned long));
		S.qh = (uint16_t *) S.ctx->memAlloc((size_t) dim * sizeof(uint16_t));
		if (!S.sqp || !S.pk || !S.qh)
			return fail(err, errlen, "device allocation (query params) failed"), false;
	}
	if (!S.oIds || S.outCap < outNeed)
	{
		changed = true;
		if (S.oDist)
			S.ctx->memFree(S.oDist);
		if (!grow(S.oIds, S.outCap, outNeed))
			return fail(err, errlen, "device allocation (results) failed"), false;
		S.oDist = (float *) S.ctx->memAlloc((size_t) outNeed * sizeof(float));
		if (!S.oDist)
			return fail(err, errlen, "device allocation (results) failed"), false;
	}
	if (changed)
		invalidateMaps();
	return true;
}

/* swar_tm: slot layout of sq_refine_swar_tm (64-byte aligned rows of 8 entries) */
bool
ensureTreeBuffers(int tasks, int k, int beta, int group, long &finOff, char *err, int errlen)
{
	int			ks = (k + 7) & ~7,
				bs = (beta + 7) & ~7,
				ngroups = (tasks + group - 1) / group;
	bool		changed = false;

	finOff = (long) tasks * ks + (long) ngroups * bs;
	if (!S.slot || S.slotCap < finOff + bs)
	{
		changed = true;
		if (!grow(S.slot, S.slotCap, (int) (finOff + bs)))
			return fail(err, errlen, "device allocation (swar_tm slots) failed"), false;
	}
	if (!S.ctr || S.ctrCap < (ngroups + 1) * 16)
	{
		changed = true;
		if (!grow(S.ctr, S.ctrCap, (ngroups + 1) * 16))
			return fail(err, errlen, "device allocation (swar_tm counters) failed"), false;
	}
	if (((uintptr_t) S.slot | (uintptr_t) S.ctr) % 64 != 0)
		return fail(err, errlen, "swar_tm buffers are not 64-byte aligned"), false;
	if (changed)
	{
		S.shape[MODE_TM] = MapShape();
		S.shape[MODE_PTM] = MapShape();
	}
	/* counters start at zero for every query */
	memset(S.ctr, 0, (size_t) (ngroups + 1) * 16 * sizeof(int));
	pxl::flushHostCache(S.ctr, (size_t) (ngroups + 1) * 16 * sizeof(int));
	return true;
}

void
enableProfiling(int mode)
{
	xpti::ProfileConfig pc;

	pc.mode = xpti::ProfileMode::HostAndDevice;
	pc.csvAppendTimestamp = false;
	S.refine[mode]->enableProfiling(pc);
	if (S.merge[mode])
		S.merge[mode]->enableProfiling(pc);
	S.profiling[mode] = true;
}

bool
ensureMaps(const MuConfig *cfg, int tasks, char *err, int errlen)
{
	int			mode = cfg->mode;
	bool		wantProf = cfg->profDir && cfg->profDir[0];
	MapShape	want;

	want.tasks = tasks;
	want.batch = cfg->batch;
	want.spread = cfg->spread;
	want.registerStatic = cfg->registerStatic;
	want.group = isTree(mode) ? cfg->group : 0;

	if (S.refine[mode] && S.shape[mode] == want)
	{
		/* tier3.mu_profile_dir may be set after the maps were built */
		if (wantProf && !S.profiling[mode])
		{
			SignalBlock sb;

			enableProfiling(mode);
		}
		return true;
	}

	SignalBlock sb;

	if (S.refine[mode])
		S.job->destroyMap(S.refine[mode]);
	if (S.merge[mode])
		S.job->destroyMap(S.merge[mode]);
	S.merge[mode] = nullptr;
	S.refine[mode] = S.job->buildMap(S.module->createFunction(refineName[mode]), tasks);
	if (!isTree(mode))
		S.merge[mode] = S.job->buildMap(S.module->createFunction("sq_merge"), 1);
	if (!S.refine[mode] || (!isTree(mode) && !S.merge[mode]))
		return fail(err, errlen, std::string("cannot build maps for ") + refineName[mode]), false;

	S.refine[mode]->setBatchSize((uint32_t) cfg->batch);
	if (S.refine[mode]->getBatchSize() != (uint32_t) cfg->batch)
		return fail(err, errlen, "setBatchSize(" + std::to_string(cfg->batch) + ") was not accepted (got " +
					std::to_string(S.refine[mode]->getBatchSize()) + ")"), false;
	if (S.merge[mode])
		S.merge[mode]->setBatchSize(1);
	S.refine[mode]->setLocalityMode(cfg->spread ? pxl::LocalityMode::SpreadMode : pxl::LocalityMode::CompactMode);

	/*
	 * Inputs: the per-query buffers always. The resident index only when
	 * tier3.mu_register_static is on: on hosts without Back-Invalidate a
	 * registered input is synchronized at every execute, which for 64+ MB of
	 * codes may cost more than the kernel (to be measured on the device).
	 */
	if (mode == 1)
		cfg->registerStatic ? S.refine[mode]->setInput(S.ids, S.sq, S.sqp) : S.refine[mode]->setInput(S.ids, S.sqp);
	else if (mode == 4)
		cfg->registerStatic ? S.refine[mode]->setInput(S.ids, S.xh, S.xnorm, S.qh)
			: S.refine[mode]->setInput(S.ids, S.qh);
	else if (mode == MODE_TM)
		cfg->registerStatic ? S.refine[mode]->setInput(S.ids, S.sq, S.nc, S.pk, S.ctr)
			: S.refine[mode]->setInput(S.ids, S.pk, S.ctr);
	else if (mode == MODE_PTM)
		cfg->registerStatic ? S.refine[mode]->setInput(S.ids, S.sq, S.sqp, S.ctr)
			: S.refine[mode]->setInput(S.ids, S.sqp, S.ctr);
	else
		cfg->registerStatic ? S.refine[mode]->setInput(S.ids, S.sq, S.nc, S.pk)
			: S.refine[mode]->setInput(S.ids, S.pk);
	if (isTree(mode))
		S.refine[mode]->setOutput(S.slot, S.ctr);
	else
	{
		S.refine[mode]->setOutput(S.oIds, S.oDist);
		S.merge[mode]->setInput(S.oIds, S.oDist);
		S.merge[mode]->setOutput(S.oIds, S.oDist);
	}
	S.profiling[mode] = false;
	if (wantProf)
		enableProfiling(mode);
	S.shape[mode] = want;
	return true;
}

/* Per-query parameters, written to device memory and flushed */
bool
prepareQuery(int mode, const float *q, const float *sqMin, const float *sqScale, int dim,
			 char *err, int errlen)
{
	if (mode == 4)
	{
		for (int d = 0; d < dim; d++)
			S.qh[d] = toHalf(q[d]);
		pxl::flushHostCache(S.qh, (size_t) dim * sizeof(uint16_t));
		return true;
	}

	float	   *qn = S.sqp;
	float	   *w = S.sqp + dim;

	for (int d = 0; d < dim; d++)
	{
		qn[d] = (q[d] - sqMin[d]) / sqScale[d];
		w[d] = sqScale[d] * sqScale[d];
	}
	if (mode == 1 || mode == MODE_PTM)
	{
		pxl::flushHostCache(S.sqp, 2 * (size_t) dim * sizeof(float));
		return true;
	}

	if (dim % 8 != 0 || dim > 256)
		return fail(err, errlen, "tier3.offload = swar/swar_pf needs dim % 8 == 0 and dim <= 256"), false;

	/* int16 T ~= t / st, t = 2 w qn; |T| * 255 * dim < 2^31 */
	const long long tmax = std::min<long long>(32767, 2147483647LL / (255LL * dim));
	double		amax = 0;
	float		t[256];
	short		T[256];

	for (int d = 0; d < dim; d++)
	{
		t[d] = 2.0f * w[d] * qn[d];
		amax = std::max(amax, (double) std::fabs(t[d]));
	}
	float		st = amax > 0 ? (float) (amax / tmax) : 1.0f;

	for (int d = 0; d < dim; d++)
		T[d] = (short) std::lround(t[d] / st);
	S.pk[0] = (unsigned long) (mode == MODE_TM ? S.tmGroup : 0) << 32;
	memcpy(S.pk, &st, sizeof(float));
	for (int j = 0; j < dim / 8; j++)
		for (int r = 0; r < 4; r++)
			S.pk[1 + 4 * j + r] = (unsigned long) (T[8 * j + r + 4] + 32768) |
				(unsigned long) (T[8 * j + r] + 32768) << 32;
	pxl::flushHostCache(S.pk, (1 + (size_t) dim / 2) * sizeof(unsigned long));
	return true;
}

}							/* namespace */

int
Tier3MuRefine(const MuConfig *cfg, uint64_t key, const uint8_t *sq, int64_t n, int dim,
			  const float *sqMin, const float *sqScale, const float *q,
			  const MuCandidate *cands, int ncands, int beta,
			  MuCandidate *out, MuTimes *times, char *notice, int noticelen,
			  char *err, int errlen)
{
	try
	{
		int			mode = cfg->mode;

		if (notice && noticelen > 0)
			notice[0] = '\0';
		if (mode < 1 || mode >= NMODES)
			return fail(err, errlen, "unknown offload mode");
		if (!cfg->kernelPath || !cfg->kernelPath[0])
			return fail(err, errlen, "tier3.mu_kernel is not set");
		if (ncands <= 0)
			return 0;
		if (n > INT32_MAX)
			return fail(err, errlen, "too many rows for int32 MU ids");
		if (cfg->batch < 1)
			return fail(err, errlen, "tier3.mu_batch must be >= 1");

		MuConfig	c2 = *cfg;

		if (isTree(mode))
		{
			/* group peers wait on each other: one task per core */
			c2.batch = 1;
			c2.group = cfg->group > 0 ? cfg->group : 8;
		}
		cfg = &c2;

		int			tasks = std::max(1, std::min(cfg->tasks, ncands));
		int			per = (ncands + tasks - 1) / tasks;

		tasks = (ncands + per - 1) / per;	/* no empty tasks */
		beta = std::min(beta, ncands);
		int			k = std::min(per, beta);
		int			slots = tasks * k;

		if (per > 0xffff || beta > 0x7fff)
			return fail(err, errlen, "alpha/beta too large for the MU kernels");
		if (isTree(mode) && (beta > 64 || k > 64))
			return fail(err, errlen, "swar_tm keeps its lists in 64-entry arrays: needs beta <= 64");

		double		t0 = nowUs();

		long		finOff = 0;

		if (!ensureContext(cfg, err, errlen) ||
			!ensureIndex(key, sq, n, dim, sqScale, err, errlen) ||
			(mode == 4 && !ensureVpeIndex(sq, sqMin, sqScale, err, errlen)) ||
			!ensureBuffers(ncands, slots, beta, dim, err, errlen) ||
			(isTree(mode) && !ensureTreeBuffers(tasks, k, beta, cfg->group, finOff, err, errlen)) ||
			!ensureMaps(cfg, tasks, err, errlen))
			return -1;
		S.tmGroup = cfg->group;
		if (!S.announced && notice && noticelen > 0)
			announce(notice, noticelen);

		t0 = nowUs();			/* setup above is one-time; time the query */
		if (!prepareQuery(mode, q, sqMin, sqScale, dim, err, errlen))
			return -1;
		for (int i = 0; i < ncands; i++)
			S.ids[i] = (int) cands[i].idx;
		pxl::flushHostCache(S.ids, (size_t) ncands * sizeof(int));

		pxl::Map   *rf = S.refine[mode];
		pxl::Map   *mg = S.merge[mode];
		pxl::Result r;
		double		t1,
					t2,
					t3;
		int			bp = beta << 16 | per;

		{
			SignalBlock sb;

			t1 = nowUs();
			execMark(true);
			if (mode == 1)
				r = rf->execute(S.ids, S.sq, S.sqp, S.oIds, S.oDist, ncands, beta, dim, per);
			else if (mode == 4)
				r = rf->execute(S.ids, S.xh, S.xnorm, S.qh, S.oIds, S.oDist, ncands, dim, bp);
			else if (mode == MODE_TM)
				r = rf->execute(S.ids, S.sq, S.nc, S.pk, S.slot, S.ctr, ncands, dim, bp);
			else if (mode == MODE_PTM)
				r = rf->execute(S.ids, S.sq, S.sqp, S.slot, S.ctr, ncands, dim, bp, cfg->group);
			else
				r = rf->execute(S.ids, S.sq, S.nc, S.pk, S.oIds, S.oDist, ncands, dim, bp);
			execMark(false);
			if (r == pxl::Result::Success)
			{
				waitMark(true);
				r = rf->synchronize();
				waitMark(false);
			}
			t2 = nowUs();
			if (r == pxl::Result::Success && mg)
			{
				execMark(true);
				r = mg->execute(S.oIds, S.oDist, slots, beta);
				execMark(false);
			}
			if (r == pxl::Result::Success && mg)
			{
				waitMark(true);
				r = mg->synchronize();
				waitMark(false);
			}
			t3 = nowUs();
		}
		if (r != pxl::Result::Success)
			return fail(err, errlen, std::string(refineName[mode]) + " / sq_merge execution failed: " +
						pxl::resultString(r));

		int			nout = 0;

		for (int b = 0; isTree(mode) && b < beta; b++)
		{
			unsigned long e = S.slot[finOff + b];
			unsigned int db = (unsigned int) (e >> 32);
			int			id = (int) (unsigned int) e;

			if (id < 0)
				break;
			out[nout].idx = id;
			memcpy(&out[nout].dist, &db, sizeof(float));
			nout++;
		}
		for (int b = 0; !isTree(mode) && b < beta; b++)
		{
			int			id = S.oIds[slots + b];

			if (id < 0)
				break;
			if (S.oDist[slots + b] < -1e29f)
				return fail(err, errlen, "sq_refine_vpe: mu::vector::dotProduct reported an error");
			out[nout].idx = id;
			out[nout].dist = S.oDist[slots + b];
			nout++;
		}
		double		t4 = nowUs();

		if (times)
		{
			times->prepUs = t1 - t0;
			times->refineUs = t2 - t1;
			times->mergeUs = t3 - t2;
			times->readUs = t4 - t3;
		}

		S.queries++;
		if (S.profiling[mode])
		{
			/* XPTI keeps the last execution of each map: export per query */
			std::string base = std::string(cfg->profDir) + "/q" + std::to_string(S.queries) + "_" + modeName[mode];

			rf->exportProfiling(base + "_refine", xpti::ExportFormat::Both);
			if (mg)
				mg->exportProfiling(base + "_merge", xpti::ExportFormat::Both);
		}
		return nout;
	}
	catch (const std::exception &e)
	{
		return fail(err, errlen, std::string("MU offload: ") + e.what());
	}
	catch (...)
	{
		return fail(err, errlen, "MU offload: unknown C++ exception");
	}
}
