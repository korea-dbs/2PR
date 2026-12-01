// faiss3tier (stock FAISS parts in 3 tiers) with stage 2 offloaded to the XCENA
// MX1 MUs through tier3mu.cpp, the same module PostgreSQL uses.
//
//   DRAM : IndexIVFPQ (PQ16)                          -> alpha candidates
//   CXL  : FAISS ScalarQuantizer QT_8bit codes (128 B) -> top beta
//          cpu     : FAISS SQ distance computer (as faiss3tier)
//          par     : MU float distance + merge kernel        (opt 2)
//          par_tm  : MU float distance + in-kernel tree merge (opt 2 + opt 3)
//          swar    : MU SWAR distance + merge (reference, out of the paper's scope)
//   SSD  : beta raw rows of base.fbin, O_DIRECT + io_uring, all in flight -> exact top 10
//
// FAISS QT_8bit decodes x = vmin + (code + 0.5) / 255 * vdiff; the MU kernels use
// x = min + scale * code, so they get scale = vdiff / 255, min = vmin + 0.5 * scale and
// compute the same squared L2 as FAISS. Every MU query is checked against the
// FAISS CPU top beta (same set, same order).
//
//   build  PREFIX BASE.fbin NLIST PQ_M            -> PREFIX.ivfpq, PREFIX.sq8
//   search PREFIX BASE.fbin QUERY.fbin GT.bin NPROBE ALPHA BETA MODE[,..] [NQ] [TASKS] [GROUP] [MUBIN] [PROFDIR]
//   (single thread; build with -DTIER3_MU to enable the MU modes)
//
// Memory placement (search): run the process under `numactl --cpunodebind=D --membind=D`
// for the DRAM tier and set CXL_NODE=<node> to put the SQ8 codes on the CXL memory
// node (numa_alloc_onnode). CXL_NODE unset or -1: SQ8 codes follow the process policy.
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/index_io.h>
#include <fcntl.h>
#include <liburing.h>
#include <numa.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef TIER3_MU
#include "tier3mu_api.h"
#endif

static std::vector<float> readFbin(const char* p, uint32_t& n, uint32_t& d)
{
    FILE* f = fopen(p, "rb");
    if (!f || fread(&n, 4, 1, f) != 1 || fread(&d, 4, 1, f) != 1)
        exit(fprintf(stderr, "read %s\n", p));
    std::vector<float> v((size_t)n * d);
    if (fread(v.data(), 4, v.size(), f) != v.size())
        exit(fprintf(stderr, "read %s data\n", p));
    fclose(f);
    return v;
}
// user-mode instruction counter of this thread (host only; the emulator guest has no PMU)
struct InstrCtr
{
    int fd = -1;
    InstrCtr()
    {
        perf_event_attr a{};
        a.type = PERF_TYPE_HARDWARE;
        a.size = sizeof a;
        a.config = PERF_COUNT_HW_INSTRUCTIONS;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        fd = (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    }
    long long read() const
    {
        long long v = 0;
        if (fd >= 0 && ::read(fd, &v, sizeof v) != sizeof v)
            v = 0;
        return v;
    }
};

static double nowUs()
{
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if (argc >= 6 && !strcmp(argv[1], "build"))
    {
        std::string pre = argv[2];
        uint32_t n, d;
        auto X = readFbin(argv[3], n, d);
        int nlist = atoi(argv[4]), pqm = atoi(argv[5]);
        auto* cq = new faiss::IndexFlatL2(d);
        faiss::IndexIVFPQ ivf(cq, d, nlist, pqm, 8);
        ivf.own_fields = true;
        ivf.train(std::min<size_t>(n, 200000), X.data());
        ivf.add(n, X.data());
        faiss::write_index(&ivf, (pre + ".ivfpq").c_str());
        faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_8bit);
        sq.train(n, X.data());
        std::vector<uint8_t> codes((size_t)n * sq.code_size);
        sq.compute_codes(X.data(), codes.data(), n);
        FILE* f = fopen((pre + ".sq8").c_str(), "wb");
        fwrite(sq.trained.data(), 4, sq.trained.size(), f);
        fwrite(codes.data(), 1, codes.size(), f);
        fclose(f);
        printf("built %s: IVF%d,PQ%d (%d B/vector) + SQ8 (%zu B/vector), n=%u d=%u\n", pre.c_str(), nlist, pqm, pqm,
               sq.code_size, n, d);
        return 0;
    }
    if (argc < 10 || strcmp(argv[1], "search"))
    {
        fprintf(stderr, "usage: faiss3tier build PREFIX BASE NLIST PQ_M\n"
                        "       faiss3tier search PREFIX BASE QUERY GT NPROBE ALPHA BETA MODE[,..] [NQ] [TASKS] [GROUP] [MUBIN] [PROFDIR]\n");
        return 2;
    }
    std::string pre = argv[2];
    const char* base = argv[3];
    uint32_t nq, d, gn, gk;
    auto Q = readFbin(argv[4], nq, d);
    FILE* g = fopen(argv[5], "rb");
    if (!g || fread(&gn, 4, 1, g) != 1 || fread(&gk, 4, 1, g) != 1)
        return fprintf(stderr, "gt\n");
    std::vector<uint32_t> G((size_t)gn * gk);
    if (fread(G.data(), 4, G.size(), g) != G.size())
        return fprintf(stderr, "gt data\n");
    fclose(g);
    int nprobe = atoi(argv[6]), alpha = atoi(argv[7]), beta = atoi(argv[8]);
    std::vector<std::string> modes;
    for (char* t = strtok(argv[9], ","); t; t = strtok(nullptr, ","))
        modes.push_back(t);
    if (argc > 10)
        nq = std::min<uint32_t>(nq, atoi(argv[10]));
    int tasks = argc > 11 ? atoi(argv[11]) : 64;
    int group = argc > 12 ? atoi(argv[12]) : 8;
    std::string mubin = argc > 13 ? argv[13] : "mu_kernel.mubin";
    std::string prof = argc > 14 ? argv[14] : "";
    const int K = 10;
    omp_set_num_threads(1);
    // MARK=1: syscall(5000)/(5001) around stage 2 only, for the stepattach tracer
    const bool mark = getenv("MARK") && atoi(getenv("MARK")) == 1;
    // MARK_FROM=n: mark only queries n.. of each mode (query 0 of the first MU mode loads the device)
    const uint32_t markFrom = getenv("MARK_FROM") ? (uint32_t)atoi(getenv("MARK_FROM")) : 0;
    InstrCtr ic;

    std::unique_ptr<faiss::IndexIVFPQ> ivf(dynamic_cast<faiss::IndexIVFPQ*>(faiss::read_index((pre + ".ivfpq").c_str())));
    ivf->nprobe = nprobe;
    const int64_t nb = ivf->ntotal;
    faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_8bit);
    sq.trained.resize(2 * d);
    const size_t sqBytes = (size_t)nb * sq.code_size;
    const int cxlNode = getenv("CXL_NODE") ? atoi(getenv("CXL_NODE")) : -1;
    uint8_t* sqc;
    if (cxlNode >= 0)
    {
        if (numa_available() < 0 || cxlNode > numa_max_node())
            return fprintf(stderr, "CXL_NODE=%d: no such NUMA node\n", cxlNode);
        sqc = (uint8_t*)numa_alloc_onnode(sqBytes, cxlNode);
    }
    else
        sqc = (uint8_t*)malloc(sqBytes);
    if (!sqc)
        return fprintf(stderr, "SQ8 allocation\n");
    {
        FILE* f = fopen((pre + ".sq8").c_str(), "rb");
        if (!f || fread(sq.trained.data(), 4, 2 * d, f) != 2 * d || fread(sqc, 1, sqBytes, f) != sqBytes)
            return fprintf(stderr, "sq8\n");
        fclose(f);
    }
    // FAISS QT_8bit parameters -> tier3 SQ parameters (see the header comment)
    std::vector<float> sqMin(d), sqScale(d);
    for (uint32_t j = 0; j < d; j++)
    {
        sqScale[j] = sq.trained[d + j] / 255.0f;
        sqMin[j] = sq.trained[j] + 0.5f * sqScale[j];
    }
    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(sq.get_distance_computer(faiss::METRIC_L2));
    dc->codes = sqc;
    dc->code_size = sq.code_size;

    int fd = open(base, O_RDONLY | O_DIRECT);
    if (fd < 0)
        return perror("open O_DIRECT"), 1;
    io_uring ring;
    if (io_uring_queue_init(std::max(64, 2 * beta), &ring, 0))
        return fprintf(stderr, "io_uring_queue_init failed (in Docker: run with --security-opt seccomp=unconfined)\n");
    const size_t rowB = 4 * d, PG = 4096;
    uint8_t* buf;
    if (posix_memalign((void**)&buf, PG, (size_t)beta * 2 * PG))
        return 1;

    printf("faiss3tier %s: IVF%zu,PQ%zu + SQ8 %.0f MB (node %s) + raw (O_DIRECT, io_uring); nprobe %d alpha %d beta %d nq %u\n",
           pre.c_str(), ivf->nlist, ivf->pq.M, sqBytes / 1e6, cxlNode >= 0 ? std::to_string(cxlNode).c_str() : "default",
           nprobe, alpha, beta, nq);
    std::vector<faiss::idx_t> cand(alpha);
    std::vector<float> cd(alpha);
    for (auto& mode : modes)
    {
        int muMode = mode == "cpu" ? 0 : mode == "par" ? 1 : mode == "swar" ? 2 : mode == "par_tm" ? 6 : -1;
        if (muMode < 0)
            return fprintf(stderr, "unknown mode %s\n", mode.c_str());
#ifndef TIER3_MU
        if (muMode > 0)
            return fprintf(stderr, "built without TIER3_MU\n");
#endif
        long hits = 0, sameSet = 0, sameOrder = 0;
        double tS1 = 0, tS2 = 0, tS3 = 0;
        std::vector<double> lat;
        long long iS1 = 0, iS2 = 0, iS3 = 0;
        for (uint32_t qi = 0; qi < nq; qi++)
        {
            const float* q = Q.data() + (size_t)qi * d;
            double a = nowUs();
            long long ia = ic.read();
            ivf->search(1, q, alpha, cd.data(), cand.data());
            int na = 0;
            std::vector<std::pair<float, faiss::idx_t>> s2;
            for (int c = 0; c < alpha; c++)
                if (cand[c] >= 0)
                    s2.push_back({0.0f, cand[c]}), na++;
            double b = nowUs();
            long long ib = ic.read();
            if (mark && qi >= markFrom)
                syscall(5000);
            int nb2 = std::min(beta, na);
            std::vector<faiss::idx_t> top(nb2);
            if (muMode == 0)
            {
                // stage 2 on the CPU: FAISS SQ8 distances + top beta
                dc->set_query(q);
                std::vector<std::pair<float, faiss::idx_t>> c2 = s2;
                for (auto& e : c2)
                    e.first = (*dc)(e.second);
                std::partial_sort(c2.begin(), c2.begin() + nb2, c2.end());
                for (int i = 0; i < nb2; i++)
                    top[i] = c2[i].second;
            }
#ifdef TIER3_MU
            else
            {
                MuConfig cfg = {muMode, mubin.c_str(), tasks, 1, 0, 0, 0, prof.c_str(), group};
                std::vector<MuCandidate> in(na), out(nb2);
                for (int i = 0; i < na; i++)
                    in[i] = {0.0f, s2[i].second};
                char notice[512], err[512];
                double m0 = nowUs();
                int nout = Tier3MuRefine(&cfg, 1, sqc, nb, d, sqMin.data(), sqScale.data(), q, in.data(), na, nb2,
                                         out.data(), nullptr, notice, sizeof notice, err, sizeof err);
                if (nout < 0)
                    return fprintf(stderr, "MU %s failed: %s\n", mode.c_str(), err);
                if (notice[0])
                    printf("%s (first call incl. device load %.1f s)\n", notice, (nowUs() - m0) / 1e6);
                nb2 = nout;
                for (int i = 0; i < nb2; i++)
                    top[i] = out[i].idx;
            }
#endif
            if (mark && qi >= markFrom)
                syscall(5001);
            long long ic2 = ic.read();
            double c = nowUs();
            (void) ic2;
            // stage 3: beta raw rows, all in flight
            for (int i = 0; i < nb2; i++)
            {
                size_t off = 8 + (size_t)top[i] * rowB, pg = off & ~(PG - 1);
                size_t len = (off + rowB > pg + PG) ? 2 * PG : PG;
                io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                io_uring_prep_read(sqe, fd, buf + (size_t)i * 2 * PG, len, pg);
            }
            io_uring_submit_and_wait(&ring, nb2);
            for (int i = 0; i < nb2; i++)
            {
                io_uring_cqe* cqe;
                io_uring_wait_cqe(&ring, &cqe);
                if (cqe->res < 0)
                    return fprintf(stderr, "read: %s\n", strerror(-cqe->res));
                io_uring_cqe_seen(&ring, cqe);
            }
            std::vector<std::pair<float, faiss::idx_t>> s3(nb2);
            for (int i = 0; i < nb2; i++)
            {
                size_t off = 8 + (size_t)top[i] * rowB;
                const float* v = (const float*)(buf + (size_t)i * 2 * PG + (off & (PG - 1)));
                float dist = 0;
                for (uint32_t j = 0; j < d; j++)
                {
                    float t = q[j] - v[j];
                    dist += t * t;
                }
                s3[i] = {dist, top[i]};
            }
            int k = std::min(K, nb2);
            std::partial_sort(s3.begin(), s3.begin() + k, s3.end());
            double e = nowUs();
            long long ie = ic.read();
            iS1 += ib - ia, iS2 += ic2 - ib, iS3 += ie - ic2;
            tS1 += b - a, tS2 += c - b, tS3 += e - c;
            lat.push_back(e - a);
            // check against the FAISS CPU top beta (not counted)
            {
                dc->set_query(q);
                std::vector<std::pair<float, faiss::idx_t>> ref = s2;
                for (auto& x : ref)
                    x.first = (*dc)(x.second);
                std::partial_sort(ref.begin(), ref.begin() + nb2, ref.end());
                int ov = 0;
                bool order = true;
                for (int i = 0; i < nb2; i++)
                {
                    order &= top[i] == ref[i].second;
                    for (int j = 0; j < nb2; j++)
                        ov += top[i] == ref[j].second;
                }
                sameSet += ov == nb2;
                sameOrder += order;
            }
            for (int r = 0; r < k; r++)
                for (int j = 0; j < K; j++)
                    if (s3[r].second == (faiss::idx_t)G[(size_t)qi * gk + j])
                    {
                        hits++;
                        break;
                    }
        }
        printf("%-7s recall@10 %.4f | top-%d vs FAISS CPU: same set %ld/%u, same order %ld/%u | s1 %.0f s2 %.0f s3 %.0f us\n",
               mode.c_str(), (double)hits / (nq * K), beta, sameSet, nq, sameOrder, nq, tS1 / nq, tS2 / nq, tS3 / nq);
        std::sort(lat.begin(), lat.end());
        printf("%-7s latency us: mean %.1f p50 %.1f p99 %.1f\n", mode.c_str(), (tS1 + tS2 + tS3) / nq, lat[lat.size() / 2],
               lat[(size_t)(0.99 * (lat.size() - 1))]);
        if (ic.fd >= 0)
            printf("%-7s host instructions/query: stage1 %.0f stage2 %.0f stage3 %.0f total %.0f\n", mode.c_str(),
                   (double)iS1 / nq, (double)iS2 / nq, (double)iS3 / nq, (double)(iS1 + iS2 + iS3) / nq);
        fflush(stdout);
    }
    io_uring_queue_exit(&ring);
    close(fd);
    free(buf);
    return 0;
}
