# Benchmarks built against a static FAISS (see docker/Dockerfile).
#   make                      CPU-only build (no XCENA SDK needed)
#   make TIER3_MU=1 PXL_SDK=/usr/local   also enables the MU offload modes of faiss3tier
FAISS_ROOT ?= /opt/faiss
FAISS_LIB  ?= $(FAISS_ROOT)/build/faiss/libfaiss.a
BLAS_LIBS  ?= -lopenblas -llapack
CXX        ?= g++
OPTFLAGS   ?= -O3 -march=native
CXXFLAGS    = $(OPTFLAGS) -std=c++20 -fopenmp -I$(FAISS_ROOT) -I.
LIBS        = $(FAISS_LIB) $(BLAS_LIBS) -lgomp -lpthread -lm -ldl

MU_SRC  = ../pgvector_tier3/src/tier3mu.cpp
ifeq ($(TIER3_MU),1)
PXL_SDK ?= /usr/local
MU_FLAGS = -DTIER3_MU -I$(PXL_SDK)/include
MU_OBJS  = $(MU_SRC)
MU_LIBS  = -L$(PXL_SDK)/lib -Wl,-rpath,$(PXL_SDK)/lib -lpxl -lxpti
endif

all: rerank_recall faiss3tier faiss_bench eqmem_bench

rerank_recall: rerank_recall.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LIBS)

faiss3tier: faiss3tier.cpp tier3mu_api.h $(MU_OBJS)
	$(CXX) $(CXXFLAGS) $(MU_FLAGS) -o $@ faiss3tier.cpp $(MU_OBJS) $(LIBS) $(MU_LIBS) -luring -lnuma

faiss_bench: faiss_bench.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LIBS)

eqmem_bench: eqmem_bench.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LIBS) -luring -lnuma

clean:
	rm -f rerank_recall faiss3tier faiss_bench eqmem_bench

.PHONY: all clean
