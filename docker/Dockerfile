# tier3: DRAM-PQ / CXL-SQ / SSD-raw vector search, PostgreSQL 18 + pgvector and FAISS.
#
#   docker build -f docker/Dockerfile -t tier3-cxl .
#   build args:
#     FAISS_OPT_LEVEL  generic | avx2 | avx512   (default avx2)
#     MARCH            -march value for pgvector and the benchmarks (default native:
#                      build the image on the machine you run it on)
#     UID              uid of the container user; pass $(id -u) so /data files are yours
#     TIER3_MU=1       also build the XCENA MU offload; needs the pxl SDK copied to
#                      docker/xcena_sdk/{include,lib} first (not redistributed here)
FROM ubuntu:24.04

ARG FAISS_OPT_LEVEL=avx2
ARG MARCH=native
ARG TIER3_MU=0
ARG PG_VERSION=18.4
ARG FAISS_COMMIT=b14b3d693161c7b1cbc5f2e398c8234b42b04c8b
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl ca-certificates bzip2 pkg-config \
        bison flex libreadline-dev zlib1g-dev libicu-dev \
        libopenblas-dev liblapack-dev libnuma-dev numactl liburing-dev \
        python3 python3-venv python3-pip sudo procps less vim-tiny bsdextrautils \
    && rm -rf /var/lib/apt/lists/*

# PostgreSQL 18 (core unmodified)
RUN curl -fsSL https://ftp.postgresql.org/pub/source/v${PG_VERSION}/postgresql-${PG_VERSION}.tar.bz2 | tar -xj -C /tmp \
    && cd /tmp/postgresql-${PG_VERSION} \
    && ./configure --prefix=/opt/pg18 --without-llvm \
    && make -j"$(nproc)" && make install \
    && rm -rf /tmp/postgresql-${PG_VERSION}
ENV PATH=/opt/pg18/bin:$PATH

# FAISS, pinned commit, static library, OpenBLAS
RUN set -e; git clone https://github.com/facebookresearch/faiss.git /opt/faiss \
    && cd /opt/faiss && git checkout ${FAISS_COMMIT} \
    && cmake -B build -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
             -DBUILD_SHARED_LIBS=OFF -DFAISS_OPT_LEVEL=${FAISS_OPT_LEVEL} -DBLA_VENDOR=OpenBLAS \
             -DCMAKE_BUILD_TYPE=Release; \
    target=faiss; [ "${FAISS_OPT_LEVEL}" = generic ] || target=faiss_${FAISS_OPT_LEVEL}; \
       make -C build -j"$(nproc)" $target \
    && ln -sf /opt/faiss/build/faiss/lib$target.a /opt/faiss/build/faiss/libfaiss_selected.a

COPY . /opt/tier3
RUN (git -C /opt/tier3 rev-parse --short HEAD 2>/dev/null || echo unknown) > /opt/tier3/VERSION && rm -rf /opt/tier3/.git
# optional XCENA SDK (headers + libs) for the MU offload
RUN if [ "${TIER3_MU}" = 1 ]; then \
        test -d /opt/tier3/docker/xcena_sdk/lib || { echo "copy the pxl SDK to docker/xcena_sdk first"; exit 1; }; \
        cp -a /opt/tier3/docker/xcena_sdk/include/. /usr/local/include/ && cp -a /opt/tier3/docker/xcena_sdk/lib/. /usr/local/lib/ && ldconfig; \
    fi

# pgvector + tier3 access methods
RUN cd /opt/tier3/pgvector_tier3 \
    && make PG_CONFIG=/opt/pg18/bin/pg_config OPTFLAGS="-march=${MARCH}" TIER3_MU=${TIER3_MU} -j"$(nproc)" \
    && make PG_CONFIG=/opt/pg18/bin/pg_config OPTFLAGS="-march=${MARCH}" TIER3_MU=${TIER3_MU} install

# benchmarks
RUN cd /opt/tier3/bench \
    && make OPTFLAGS="-O3 -march=${MARCH}" FAISS_LIB=/opt/faiss/build/faiss/libfaiss_selected.a \
            TIER3_MU=${TIER3_MU} PXL_SDK=/usr/local

# Python for data preparation and the PostgreSQL drivers
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir numpy pyarrow "psycopg[binary]"
ENV PATH=/opt/venv/bin:/opt/tier3/bench:/opt/tier3/scripts:$PATH

# PostgreSQL refuses to run as root. Give the container user your host uid
# (--build-arg UID=$(id -u)) so files under the /data bind mount belong to you.
ARG UID=1000
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && useradd -m -s /bin/bash -u ${UID} bench && echo "bench ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/bench
USER bench
WORKDIR /opt/tier3
CMD ["bash"]
