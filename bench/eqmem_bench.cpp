// Equal-memory comparison: latency and throughput of vector search configurations
// that get the same fast-memory budget (DRAM + CXL), with raw vectors on the SSD.
//
//   tier3:PREFIX   IVF-PQ (process memory, DRAM node) -> SQ8 (CXL_NODE) top beta
//                  -> beta raw rows from the SSD (O_DIRECT, io_uring) -> top 10
//                  PREFIX.ivfpq / PREFIX.sq8 from `faiss3tier build`
//                  params  nprobe:alpha:beta
//   mem:INDEX      any FAISS IVF index file (built with `eqmem_bench build`), wholly in
//                  process memory (place it with numactl --membind); top beta from the
//                  index, then beta raw rows from the SSD -> top 10; beta 0 = top 10 straight
//                  from the index (no SSD)
//                  params  nprobe:beta
//
//   eqmem_bench build  OUT.index BASE.fbin FACTORY      e.g. "IVF1000,SQ8", "IVF1000,PQ64",
//                                                        "HRk,IVF1000,RaBitQfs4"
//   eqmem_bench search CONFIG BASE.fbin QUERY.fbin GT.bin THREADS[,..] NQ PARAMS [PARAMS ..]
//
// One query per search() call; each thread owns its io_uring ring and buffers. The
// queries are spread over the threads with an atomic counter; QPS = NQ / wall time.
// Memory: serialized size of the index (= resident bytes of codes, ids, centroids,
// codebooks) and of the SQ8 codes, printed per configuration.
// CPU instructions: user-mode instructions per query (perf_event, each thread counts
// itself), split into stage 1 (index search), stage 2 (tier3: SQ8 on CXL), stage 3
// (raw rerank incl. io_uring submit/reap); kernel I/O work is not included. -1 when
// perf events are unavailable (perf_event_paranoid > 2 or blocked by seccomp).
// Output: one CSV line per (params, threads), prefixed "csv,".
#include <faiss/IndexIVF.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/impl/io.h>
#include <faiss/index_factory.h>
#include <faiss/index_io.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <liburing.h>
#include <sys/syscall.h>
#include <numa.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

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
// user-mode instructions retired by the calling thread (-1 if perf events are unavailable)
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
    ~InstrCtr()
    {
        if (fd >= 0)
            close(fd);
    }
    long long read() const
    {
        long long v = 0;
        if (fd < 0 || ::read(fd, &v, sizeof v) != sizeof v)
            return 0;
        return v;
    }
};

static double nowUs()
{
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static faiss::IndexIVF* ivfOf(faiss::Index* idx)
{
    auto* pt = dynamic_cast<faiss::IndexPreTransform*>(idx);
    auto* ivf = dynamic_cast<faiss::IndexIVF*>(pt ? pt->index : idx);
    if (!ivf)
        exit(fprintf(stderr, "not an IVF index\n"));
    return ivf;
}
static size_t serializedBytes(const faiss::Index* idx)
{
    faiss::VectorIOWriter w;
    faiss::write_index(idx, &w);
    return w.data.size();
}

// raw rows of base.fbin read with O_DIRECT: all requests in flight at once
struct RawReader
{
    int fd;
    size_t d, rowB;
    io_uring ring;
    uint8_t* buf;
    int cap;
    static constexpr size_t PG = 4096;
    RawReader(int fd_, size_t d_, int cap_) : fd(fd_), d(d_), rowB(4 * d_), cap(std::max(cap_, 1))
    {
        if (io_uring_queue_init(std::max(64, 2 * cap), &ring, 0))
            exit(fprintf(stderr, "io_uring_queue_init failed (in Docker: --security-opt seccomp=unconfined)\n"));
        if (posix_memalign((void**)&buf, PG, (size_t)cap * 2 * PG))
            exit(1);
    }
    ~RawReader()
    {
        io_uring_queue_exit(&ring);
        free(buf);
    }
    // exact squared L2 of q to rows ids[0..m); returns the number of 4 KB pages read
    int distances(const float* q, const faiss::idx_t* ids, int m, float* out)
    {
        int pages = 0;
        for (int b = 0; b < m; b++)
        {
            size_t off = 8 + (size_t)ids[b] * rowB, pg = off & ~(PG - 1);
            size_t len = (off + rowB > pg + PG) ? 2 * PG : PG;
            pages += (int)(len / PG);
            io_uring_sqe* sqe = io_uring_get_sqe(&ring);
            io_uring_prep_read(sqe, fd, buf + (size_t)b * 2 * PG, len, pg);
            io_uring_sqe_set_data64(sqe, b);
        }
        io_uring_submit(&ring);
        for (int got = 0; got < m; got++)
        {
            io_uring_cqe* cqe;
            if (io_uring_wait_cqe(&ring, &cqe) || cqe->res < 0)
                exit(fprintf(stderr, "raw read failed\n"));
            int b = (int)io_uring_cqe_get_data64(cqe);
            io_uring_cqe_seen(&ring, cqe);
            size_t off = 8 + (size_t)ids[b] * rowB;
            const float* v = (const float*)(buf + (size_t)b * 2 * PG + (off & (PG - 1)));
            float s = 0;
            for (size_t j = 0; j < d; j++)
            {
                float t = q[j] - v[j];
                s += t * t;
            }
            out[b] = s;
        }
        return pages;
    }
};

int main(int argc, char** argv)
{
    if (argc >= 5 && !strcmp(argv[1], "build"))
    {
        uint32_t n, d;
        auto X = readFbin(argv[3], n, d);
        std::unique_ptr<faiss::Index> idx(faiss::index_factory(d, argv[4]));
        double t0 = nowUs();
        idx->train(std::min<size_t>(n, 200000), X.data());
        idx->add(n, X.data());
        faiss::write_index(idx.get(), argv[2]);
        printf("built %s (%s) in %.0f s, %.1f MB\n", argv[2], argv[4], (nowUs() - t0) / 1e6,
               serializedBytes(idx.get()) / 1048576.0);
        return 0;
    }
    if (argc < 9 || strcmp(argv[1], "search"))
    {
        fprintf(stderr, "usage: eqmem_bench build OUT BASE FACTORY\n"
                        "       eqmem_bench search tier3:PREFIX|mem:INDEX BASE QUERY GT THREADS[,..] NQ PARAMS..\n");
        return 2;
    }
    std::string cfg = argv[2];
    const bool tier3 = cfg.rfind("tier3:", 0) == 0;
    if (!tier3 && cfg.rfind("mem:", 0) != 0)
        return fprintf(stderr, "CONFIG must be tier3:PREFIX or mem:INDEX\n");
    std::string path = cfg.substr(cfg.find(':') + 1);
    uint32_t nq, d, gn, gk;
    auto Q = readFbin(argv[4], nq, d);
    FILE* g = fopen(argv[5], "rb");
    if (!g || fread(&gn, 4, 1, g) != 1 || fread(&gk, 4, 1, g) != 1)
        return fprintf(stderr, "gt\n");
    std::vector<uint32_t> G((size_t)gn * gk);
    if (fread(G.data(), 4, G.size(), g) != G.size())
        return fprintf(stderr, "gt data\n");
    fclose(g);
    std::vector<int> threads;
    for (char* t = strtok(argv[6], ","); t; t = strtok(nullptr, ","))
        threads.push_back(atoi(t));
    nq = std::min<uint32_t>(nq, atoi(argv[7]));
    const int K = 10;
    omp_set_num_threads(1);

    // indexes
    std::unique_ptr<faiss::Index> idx(faiss::read_index((tier3 ? path + ".ivfpq" : path).c_str()));
    faiss::IndexIVF* ivf = ivfOf(idx.get());
    const int64_t nb = ivf->ntotal;
    const double idxMB = serializedBytes(idx.get()) / 1048576.0;
    faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_8bit);
    uint8_t* sqc = nullptr;
    size_t sqBytes = 0;
    const int cxlNode = getenv("CXL_NODE") ? atoi(getenv("CXL_NODE")) : -1;
    if (tier3)
    {
        sq.trained.resize(2 * d);
        sqBytes = (size_t)nb * sq.code_size;
        sqc = (uint8_t*)(cxlNode >= 0 ? numa_alloc_onnode(sqBytes, cxlNode) : malloc(sqBytes));
        FILE* f = fopen((path + ".sq8").c_str(), "rb");
        if (!sqc || !f || fread(sq.trained.data(), 4, 2 * d, f) != 2 * d || fread(sqc, 1, sqBytes, f) != sqBytes)
            return fprintf(stderr, "sq8\n");
        fclose(f);
    }
    int fd = open(argv[3], O_RDONLY | O_DIRECT);
    if (fd < 0)
        return perror("open O_DIRECT"), 1;
    printf("# %s: index %.1f MB%s, n=%ld d=%u nq=%u\n", cfg.c_str(), idxMB,
           tier3 ? (", SQ8 " + std::to_string(sqBytes / 1048576.0) + " MB on node " + std::to_string(cxlNode)).c_str()
                 : "",
           (long)nb, d, nq);

    for (int pi = 8; pi < argc; pi++)
    {
        int np = 0, alpha = 0, beta = 0;
        if (tier3 ? sscanf(argv[pi], "%d:%d:%d", &np, &alpha, &beta) != 3 : sscanf(argv[pi], "%d:%d", &np, &beta) != 2)
            return fprintf(stderr, "bad params %s\n", argv[pi]);
        ivf->nprobe = np;
        const int k1 = tier3 ? alpha : std::max(beta, K); // stage 1 result size
        for (int T : threads)
        {
            std::vector<faiss::idx_t> L((size_t)nq * K, -1);
            std::vector<double> lat(nq);
            std::vector<long> pages(nq);
            std::atomic<uint32_t> next{0};
            std::atomic<long long> iS1{0}, iS2{0}, iS3{0};
            std::atomic<bool> haveCtr{true};
            auto worker = [&](uint32_t lo, uint32_t hi, bool timed) {
                omp_set_num_threads(1);
                RawReader rr(fd, d, std::max(beta, 1));
                InstrCtr ic;
                if (timed && ic.fd < 0)
                    haveCtr = false;
                long long a1 = 0, a2 = 0, a3 = 0;
                std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc;
                if (tier3)
                {
                    dc.reset(sq.get_distance_computer(faiss::METRIC_L2));
                    dc->codes = sqc;
                    dc->code_size = sq.code_size;
                }
                std::vector<faiss::idx_t> c1(k1), c2(std::max(beta, 1));
                std::vector<float> d1(k1), d3(std::max(beta, 1));
                std::vector<std::pair<float, faiss::idx_t>> s(k1);
                for (uint32_t i;;)
                {
                    i = timed ? next++ : lo++;
                    if (i >= (timed ? nq : hi))
                        break;
                    const float* q = Q.data() + (size_t)i * d;
                    double t0 = nowUs();
                    long long x0 = ic.read();
                    idx->search(1, q, k1, d1.data(), c1.data());
                    long long x1 = ic.read();
                    int m = 0;
                    if (tier3)
                    {
                        dc->set_query(q);
                        int na = 0;
                        for (int c = 0; c < k1; c++)
                            if (c1[c] >= 0)
                                s[na++] = {(*dc)(c1[c]), c1[c]};
                        m = std::min(beta, na);
                        std::partial_sort(s.begin(), s.begin() + m, s.begin() + na);
                        for (int b = 0; b < m; b++)
                            c2[b] = s[b].second;
                    }
                    else if (beta > 0)
                        for (int c = 0; c < k1 && c < beta; c++)
                            if (c1[c] >= 0)
                                c2[m++] = c1[c];
                    long long x2 = ic.read();
                    if (tier3 || beta > 0)
                    {
                        long pg = rr.distances(q, c2.data(), m, d3.data());
                        std::vector<std::pair<float, faiss::idx_t>> r(m);
                        for (int b = 0; b < m; b++)
                            r[b] = {d3[b], c2[b]};
                        int k = std::min(K, m);
                        std::partial_sort(r.begin(), r.begin() + k, r.end());
                        if (timed)
                        {
                            for (int c = 0; c < k; c++)
                                L[(size_t)i * K + c] = r[c].second;
                            pages[i] = pg;
                        }
                    }
                    else if (timed)
                        for (int c = 0; c < K; c++)
                            L[(size_t)i * K + c] = c1[c];
                    if (timed)
                    {
                        lat[i] = nowUs() - t0;
                        long long x3 = ic.read();
                        a1 += x1 - x0, a2 += x2 - x1, a3 += x3 - x2;
                    }
                }
                iS1 += a1, iS2 += a2, iS3 += a3;
            };
            worker(0, std::min<uint32_t>(nq, 50), false); // warm-up (CPU caches, TLB; O_DIRECT so no page cache)
            double w0 = nowUs();
            std::vector<std::thread> th;
            for (int t = 0; t < T; t++)
                th.emplace_back(worker, 0, 0, true);
            for (auto& x : th)
                x.join();
            double wall = nowUs() - w0;
            long hits = 0, pg = 0;
            for (uint32_t i = 0; i < nq; i++)
            {
                pg += pages[i];
                for (int a = 0; a < K; a++)
                    for (int b = 0; b < K; b++)
                        if (L[(size_t)i * K + a] == (faiss::idx_t)G[(size_t)i * gk + b])
                        {
                            hits++;
                            break;
                        }
            }
            std::vector<double> sl = lat;
            std::sort(sl.begin(), sl.end());
            double mean = 0;
            for (double x : lat)
                mean += x;
            double c1q = haveCtr ? (double)iS1 / nq : -1, c2q = haveCtr ? (double)iS2 / nq : -1,
                   c3q = haveCtr ? (double)iS3 / nq : -1;
            // csv,config,params,threads,recall,qps,mean_us,p50_us,p99_us,ssd_pages_per_q,index_MB,sq8_MB,
            //     cpu_instr_per_q,cpu_instr_s1,cpu_instr_s2,cpu_instr_s3
            printf("csv,%s,%s,%d,%.4f,%.0f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.0f,%.0f,%.0f,%.0f\n", cfg.c_str(), argv[pi], T,
                   (double)hits / (nq * K), nq / wall * 1e6, mean / nq, sl[nq / 2], sl[(size_t)(0.99 * (nq - 1))],
                   (double)pg / nq, idxMB, sqBytes / 1048576.0, haveCtr ? c1q + c2q + c3q : -1, c1q, c2q, c3q);
            fflush(stdout);
        }
    }
    close(fd);
    return 0;
}
