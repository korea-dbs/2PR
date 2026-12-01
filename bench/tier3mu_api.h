// C interface of src/pgvector_tier3/src/tier3mu.cpp (mirrors Tier3MuConfig,
// Tier3MuTimes, Tier3Candidate in tier3.h). Keep the three in sync.
#pragma once
#include <stdint.h>

extern "C" {
typedef struct MuCandidate
{
    float dist;
    int64_t idx;
} MuCandidate;

typedef struct MuConfig
{
    int mode;               // 1 par, 2 swar, 3 swar_pf, 4 vpe, 5 swar_tm
    const char* kernelPath; // mu_kernel.mubin
    int tasks;
    int batch;              // tasks per MU core back to back (pxl default 16)
    int subs;               // 0 = createJob() default
    int spread;             // 0 compact, 1 spread
    int registerStatic;     // register the resident index as Map input
    const char* profDir;    // "" = no XPTI export
    int group;              // swar_tm: tasks per merge group
} MuConfig;

typedef struct MuTimes
{
    double prepUs, refineUs, mergeUs, readUs;
} MuTimes;

int Tier3MuRefine(const MuConfig* cfg, uint64_t key, const uint8_t* sq, int64_t n, int dim, const float* sqMin,
                  const float* sqScale, const float* q, const MuCandidate* cands, int ncands, int beta,
                  MuCandidate* out, MuTimes* times, char* notice, int noticelen, char* err, int errlen);
}
