// Vanilla FAISS baseline for the tier3 comparison (SIFT 500k, same files as
// DiskANN/PipeANN/tier3_engine). Built against FAISS compiled for x86-64-v2
// (SSE4.2, FAISS_OPT_LEVEL=generic) with static MKL, so the same binary runs on
// the host and inside the XCENA emulator guest (no AVX there).
//
//   build  TYPE OUT.index BASE.fbin [PQ_M=16]   TYPE: ivfflat | ivfpq_refine | hnsw
//   search IN.index QUERY.fbin GT.bin K PARAM [NQ] [MARK]
//          PARAM = nprobe (IVF) or efSearch (HNSW); for ivfpq_refine "nprobe:kfactor"
//          one query per search() call (latency-style, no batching), 1 thread
//          MARK=1: syscall(5000)/(5001) around each query for the stepattach tracer
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexRefine.h>
#include <faiss/index_io.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <omp.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static std::vector<float> readFbin(const char* p, uint32_t& n, uint32_t& d)
{
    FILE* f = fopen(p, "rb");
    if (!f || fread(&n, 4, 1, f) != 1 || fread(&d, 4, 1, f) != 1) { fprintf(stderr, "cannot read %s\n", p); exit(1); }
    std::vector<float> v((size_t)n * d);
    if (fread(v.data(), 4, v.size(), f) != v.size()) { fprintf(stderr, "short read %s\n", p); exit(1); }
    fclose(f);
    return v;
}

static double nowUs()
{
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    omp_set_num_threads(1);
    if (argc >= 5 && !strcmp(argv[1], "build"))
    {
        std::string type = argv[2];
        uint32_t n, d;
        auto xb = readFbin(argv[4], n, d);
        omp_set_num_threads(32);  // build only
        faiss::IndexFlatL2* q = new faiss::IndexFlatL2(d);
        std::unique_ptr<faiss::Index> idx;
        double t0 = nowUs();
        if (type == "ivfflat")
        {
            auto* i = new faiss::IndexIVFFlat(q, d, 1000);
            i->own_fields = true;
            idx.reset(i);
        }
        else if (type == "ivfpq_refine")
        {
            int pqm = argc > 5 ? atoi(argv[5]) : 16;  // PQ m x 8 bit = m B/vector, like tier3
            auto* i = new faiss::IndexIVFPQ(q, d, 1000, pqm, 8);
            i->own_fields = true;
            auto* r = new faiss::IndexRefineFlat(i);
            r->own_fields = true;
            idx.reset(r);
        }
        else if (type == "hnsw")
        {
            delete q;
            auto* h = new faiss::IndexHNSWFlat(d, 16);
            h->hnsw.efConstruction = 64;
            idx.reset(h);
        }
        else { fprintf(stderr, "unknown type %s\n", type.c_str()); return 1; }
        idx->train(n, xb.data());
        idx->add(n, xb.data());
        faiss::write_index(idx.get(), argv[3]);
        printf("built %s: n=%u d=%u in %.1f s -> %s\n", type.c_str(), n, d, (nowUs() - t0) / 1e6, argv[3]);
        return 0;
    }
    if (argc >= 7 && !strcmp(argv[1], "search"))
    {
        std::unique_ptr<faiss::Index> idx(faiss::read_index(argv[2]));
        uint32_t nq, d, gn, gk;
        auto xq = readFbin(argv[3], nq, d);
        FILE* g = fopen(argv[4], "rb");
        if (!g || fread(&gn, 4, 1, g) != 1 || fread(&gk, 4, 1, g) != 1) return 1;
        std::vector<uint32_t> gt((size_t)gn * gk);
        if (fread(gt.data(), 4, gt.size(), g) != gt.size()) return 1;
        fclose(g);
        int k = atoi(argv[5]);
        std::string param = argv[6];
        int use = argc > 7 ? std::min<int>(atoi(argv[7]), nq) : nq;
        bool mark = argc > 8 && atoi(argv[8]) == 1;
        std::unique_ptr<faiss::SearchParameters> sp;
        if (auto* r = dynamic_cast<faiss::IndexRefine*>(idx.get()))
        {
            int np = atoi(param.c_str());
            auto c = param.find(':');
            r->k_factor = c == std::string::npos ? 4.0f : atof(param.c_str() + c + 1);
            dynamic_cast<faiss::IndexIVF*>(r->base_index)->nprobe = np;
        }
        else if (auto* iv = dynamic_cast<faiss::IndexIVF*>(idx.get()))
            iv->nprobe = atoi(param.c_str());
        else if (auto* h = dynamic_cast<faiss::IndexHNSW*>(idx.get()))
            h->hnsw.efSearch = atoi(param.c_str());
        std::vector<float> D(k);
        std::vector<faiss::idx_t> I(k);
        long hits = 0;
        double t = 0;
        for (int qi = 0; qi < use; qi++)
        {
            if (mark)
                syscall(5000);
            double a = nowUs();
            idx->search(1, &xq[(size_t)qi * d], k, D.data(), I.data());
            t += nowUs() - a;
            if (mark)
                syscall(5001);
            for (int r = 0; r < k && r < 10; r++)
                for (int j = 0; j < 10; j++)
                    hits += I[r] == (faiss::idx_t)gt[(size_t)qi * gk + j];
        }
        printf("search %s param %s nq %d recall@10 %.4f mean %.1f us\n", argv[2], param.c_str(), use,
               (double)hits / (use * 10.0), t / use);
        return 0;
    }
    fprintf(stderr, "usage: faiss_bench build TYPE OUT BASE | search IDX QUERY GT K PARAM [NQ] [MARK]\n");
    return 2;
}
