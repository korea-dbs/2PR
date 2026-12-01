// Why two reranking phases: recall@10 of four pipelines on the SAME stage-1
// candidates (IVF-PQ top-alpha), at low/medium nprobe.
//
//   PQ only            : top-10 by PQ (ADC) distance                    raw reads/query: 0
//   PQ + raw           : alpha candidates reranked by exact L2          raw reads/query: alpha
//   PQ + SQ            : alpha candidates reranked by SQ8 distance      raw reads/query: 0
//   PQ + SQ + raw (2P) : SQ8 alpha -> beta, then exact L2 beta -> 10    raw reads/query: beta
//
// Exact ground truth is computed here with IndexFlatL2 (the parquet neighbor
// files of SIFT/GloVe in test_data are empty). GloVe is expected L2-normalized
// already (angular -> L2).
//
// usage: rerank_recall BASE.fbin QUERY.fbin NLIST PQ_M NPROBES ALPHAS BETAS OUT.csv [NQ] [SQ_BITS=8|6|4]
//        lists comma separated, e.g. 1,2,4,8,16  50,100,200,400  10,20,40
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/impl/ScalarQuantizer.h>
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <set>
#include <string>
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
static std::vector<int> list(const char* s)
{
    std::vector<int> v;
    std::string t = s;
    for (size_t a = 0, b; a <= t.size(); a = b + 1)
    {
        b = t.find(',', a);
        if (b == std::string::npos)
            b = t.size();
        if (b > a)
            v.push_back(atoi(t.substr(a, b - a).c_str()));
    }
    return v;
}

int main(int argc, char** argv)
{
    if (argc < 9)
        return fprintf(stderr, "usage: rerank_recall BASE QUERY NLIST PQ_M NPROBES ALPHAS BETAS OUT.csv [NQ]\n"), 2;
    uint32_t n, d, nq, dq;
    auto X = readFbin(argv[1], n, d);
    auto Q = readFbin(argv[2], nq, dq);
    int nlist = atoi(argv[3]), pqm = atoi(argv[4]);
    auto probes = list(argv[5]), alphas = list(argv[6]), betas = list(argv[7]);
    FILE* out = fopen(argv[8], "w");
    if (argc > 9 && atoi(argv[9]) > 0)
        nq = std::min<uint32_t>(nq, atoi(argv[9]));
    int sqBits = argc > 10 ? atoi(argv[10]) : 8;
    auto qt = sqBits == 4 ? faiss::ScalarQuantizer::QT_4bit : sqBits == 6 ? faiss::ScalarQuantizer::QT_6bit
                                                                         : faiss::ScalarQuantizer::QT_8bit;
    const int K = 10;
    int amax = *std::max_element(alphas.begin(), alphas.end());
    printf("n=%u d=%u nq=%u nlist=%d pq_m=%d (%d B/vector)\n", n, d, nq, nlist, pqm, pqm);

    // exact ground truth
    std::vector<faiss::idx_t> gt((size_t)nq * K);
    {
        faiss::IndexFlatL2 flat(d);
        flat.add(n, X.data());
        std::vector<float> D((size_t)nq * K);
        flat.search(nq, Q.data(), K, D.data(), gt.data());
    }
    // stage 1 index and the SQ8 tier
    faiss::IndexFlatL2 cq(d);
    faiss::IndexIVFPQ ivf(&cq, d, nlist, pqm, 8);
    ivf.train(std::min<size_t>(n, 200000), X.data());
    ivf.add(n, X.data());
    faiss::ScalarQuantizer sq(d, qt);
    sq.train(n, X.data());
    std::vector<uint8_t> codes((size_t)n * sq.code_size);
    sq.compute_codes(X.data(), codes.data(), n);
    printf("built IVF%d,PQ%d and SQ%d (%zu B/vector)\n", nlist, pqm, sqBits, sq.code_size);
    // no quantization: IVFFlat over the same coarse centroids (exact distances to every vector of the probed lists)
    faiss::IndexIVFFlat ivfFlat(ivf.quantizer, d, nlist);
    ivfFlat.is_trained = true;
    ivfFlat.add(n, X.data());
    auto hitsOf = [&](const std::vector<faiss::idx_t>& I, int k) {
        long h = 0;
        for (uint32_t qi = 0; qi < nq; qi++)
            for (int r = 0; r < k; r++)
                for (int j = 0; j < 10; j++)
                    if (I[(size_t)qi * k + r] == gt[(size_t)qi * 10 + j])
                    {
                        h++;
                        break;
                    }
        return h;
    };
    {
        printf("IVFFlat (raw vectors, no quantization), same centroids:\n");
        for (int np : probes)
        {
            ivfFlat.nprobe = np;
            std::vector<faiss::idx_t> I((size_t)nq * 10);
            std::vector<float> Dd((size_t)nq * 10);
            ivfFlat.search(nq, Q.data(), 10, Dd.data(), I.data());
            size_t scanned = 0;
            printf("  nprobe %4d  recall@10 %.4f\n", np, hitsOf(I, 10) / ((double)nq * 10));
            (void)scanned;
        }
    }

    fprintf(out, "nprobe,alpha,beta,pq_only,pq_raw,pq_sq,pq_sq_raw,raw_reads_pq_raw,raw_reads_2p\n");
    printf("%6s %6s %5s | %8s %8s %8s %10s | raw reads/query: PQ+raw vs 2-phase\n", "nprobe", "alpha", "beta",
           "PQ", "PQ+raw", "PQ+SQ", "PQ+SQ+raw");
    auto recall = [&](const std::vector<faiss::idx_t>& top, uint32_t qi) {
        int h = 0;
        for (int r = 0; r < K && r < (int)top.size(); r++)
            for (int j = 0; j < K; j++)
                if (top[r] == gt[(size_t)qi * K + j])
                {
                    h++;
                    break;
                }
        return h;
    };
    for (int np : probes)
    {
        ivf.nprobe = np;
        std::vector<faiss::idx_t> C((size_t)nq * amax);
        std::vector<float> CD((size_t)nq * amax);
        ivf.search(nq, Q.data(), amax, CD.data(), C.data());
        for (int alpha : alphas)
        {
            // per query: PQ order (as returned), exact and SQ distances of the alpha prefix
            std::vector<std::vector<std::pair<float, faiss::idx_t>>> ex(nq), sd(nq);
            long hPQ = 0, hRaw = 0, hSQ = 0;
#pragma omp parallel for reduction(+ : hPQ, hRaw, hSQ) schedule(dynamic)
            for (uint32_t qi = 0; qi < nq; qi++)
            {
                const float* q = Q.data() + (size_t)qi * d;
                std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(sq.get_distance_computer(faiss::METRIC_L2));
                dc->codes = codes.data();
                dc->code_size = sq.code_size;
                dc->set_query(q);
                std::vector<faiss::idx_t> pq;
                for (int c = 0; c < alpha; c++)
                {
                    faiss::idx_t id = C[(size_t)qi * amax + c];
                    if (id < 0)
                        continue;
                    pq.push_back(id);
                    const float* x = X.data() + (size_t)id * d;
                    float e = 0;
                    for (uint32_t j = 0; j < d; j++)
                    {
                        float t = q[j] - x[j];
                        e += t * t;
                    }
                    ex[qi].push_back({e, id});
                    sd[qi].push_back({(*dc)(id), id});
                }
                std::sort(ex[qi].begin(), ex[qi].end());
                std::sort(sd[qi].begin(), sd[qi].end());
                std::vector<faiss::idx_t> a, b;
                for (auto& p : ex[qi])
                    a.push_back(p.second);
                for (auto& p : sd[qi])
                    b.push_back(p.second);
                hPQ += recall(pq, qi);
                hRaw += recall(a, qi);
                hSQ += recall(b, qi);
            }
            for (int beta : betas)
            {
                if (beta > alpha)
                    continue;
                long h2 = 0;
#pragma omp parallel for reduction(+ : h2)
                for (uint32_t qi = 0; qi < nq; qi++)
                {
                    const float* q = Q.data() + (size_t)qi * d;
                    std::vector<std::pair<float, faiss::idx_t>> r;
                    for (int i = 0; i < beta && i < (int)sd[qi].size(); i++)
                    {
                        faiss::idx_t id = sd[qi][i].second;
                        const float* x = X.data() + (size_t)id * d;
                        float e = 0;
                        for (uint32_t j = 0; j < d; j++)
                        {
                            float t = q[j] - x[j];
                            e += t * t;
                        }
                        r.push_back({e, id});
                    }
                    std::sort(r.begin(), r.end());
                    std::vector<faiss::idx_t> top;
                    for (auto& p : r)
                        top.push_back(p.second);
                    h2 += recall(top, qi);
                }
                double den = (double)nq * K;
                printf("%6d %6d %5d | %8.4f %8.4f %8.4f %10.4f | %d vs %d\n", np, alpha, beta, hPQ / den, hRaw / den,
                       hSQ / den, h2 / den, alpha, beta);
                fprintf(out, "%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%d,%d\n", np, alpha, beta, hPQ / den, hRaw / den, hSQ / den,
                        h2 / den, alpha, beta);
                fflush(stdout);
            }
        }
    }
    fclose(out);
    return 0;
}
