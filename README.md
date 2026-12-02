# tier3: DRAM-PQ / CXL-SQ / SSD-raw vector search with two-phase reranking

Experiment package for a three-tier vector index on a server with **real CXL memory**:

| tier | holds | bytes/vector (SIFT, 128-d) | used for |
|---|---|---|---|
| DRAM | IVF lists + PQ codes | 16 | stage 1: PQ (ADC) scan -> top **α** candidates |
| CXL memory | SQ8 codes | 128 | stage 2: SQ distance on α -> top **β** |
| SSD | raw float vectors | 512 | stage 3: exact distance on β -> top 10 |

Two implementations share the same design:

* **PostgreSQL 18 + pgvector 0.8.4** with three new index access methods (`tier3`, `tier3ivf`,
  `tier3hnsw`). The PostgreSQL core is unmodified; raw vectors are the heap table.
* **faiss3tier**: the same pipeline built from stock FAISS parts (IndexIVFPQ, ScalarQuantizer,
  O_DIRECT + io_uring reads of the raw file).

Optionally, stage 2 runs on the MU cores of an XCENA MX1 CXL device (`TIER3_MU=1`, needs the
vendor SDK, see below). Without it, stage 2 runs on the host CPU reading SQ8 from CXL memory.

## Quick start

```bash
git clone <this repo> tier3 && cd tier3
docker build -f docker/Dockerfile --build-arg UID=$(id -u) -t tier3-cxl .   # ~20 min; build on the test machine

# an SSD directory for data, indexes, the PostgreSQL cluster and results (~30 GB)
mkdir -p /ssd/tier3data
docker run --rm -it --cap-add SYS_NICE --security-opt seccomp=unconfined --shm-size 16g \
    -v /ssd/tier3data:/data tier3-cxl

# inside the container
scripts/00_check_system.sh        # NUMA layout, picks the CXL node, O_DIRECT check, bandwidth per node
scripts/run_all.sh                # everything below, in order
```

`scripts/config.env` holds every knob. The most important ones, overridable per command:

| variable | default | meaning |
|---|---|---|
| `DRAM_NODE` | 0 | NUMA node with the CPUs and local DRAM |
| `CXL_NODE` | auto | CXL memory node; `auto` = first CPU-less node (none found: stop, unless `ALLOW_NO_CXL=1`) |
| `DATASETS` | `sift glove` | SIFT 500k (128-d, L2), GloVe 1M (200-d, cosine as L2 on unit vectors) |
| `LAT_NQ` | 1000 | queries per latency point |

Example: `DRAM_NODE=0 CXL_NODE=2 DATASETS=sift scripts/20_faiss3tier.sh`

## Steps

| script | what it does | output (`$DATA_DIR/results/...`) |
|---|---|---|
| `00_check_system.sh` | NUMA table, CXL node choice, O_DIRECT test, read bandwidth per node | stdout |
| `01_get_data.sh` | downloads the VectorDBBench parquet files, writes `base.fbin`, `query.fbin`, exact `gt.bin` (top-100) | `$DATA_DIR/<dataset>/` |
| `10_recall_study.sh` | recall@10 of PQ only / PQ+raw / PQ+SQ / PQ+SQ+raw (2-phase) on the same candidates, SQ8/6/4, plus the IVFFlat (no quantization) bound | `recall/<ds>_sq<b>.csv`, `.log` |
| `20_faiss3tier.sh` | faiss3tier latency and recall, SQ8 on CXL vs on DRAM, raw rows from the SSD | `faiss3tier/<ds>.csv`, `.log` |
| `21_faiss_baselines.sh` | stock FAISS IVFFlat / IVFPQ+refine / HNSW, all in DRAM (`PLACE=cxl`: all on CXL) | `faiss_baselines/<ds>_<place>.log` |
| `22_eqmem.sh` | equal fast-memory budget: tier3 (DRAM PQ + CXL SQ8 + SSD raw) vs FAISS IVF-SQ8 / IVF-PQ(big) / IVF-RaBitQ sized to the same MB, wholly in DRAM (`PLACE="dram cxl"`: also wholly on CXL), with and without SSD rerank; 1-thread latency and QPS at `THREADS`; best point per recall target | `eqmem/<ds>.csv`, `<ds>_summary.md` |
| `30_pg_setup.sh` | creates and starts the PostgreSQL cluster (tier3 regions on DRAM/CXL nodes, `debug_io_direct=data`) | `$DATA_DIR/pgdata` |
| `31_pg_tier3.sh` | loads the data, builds `tier3ivf` (+ stock `ivfflat`, `hnsw`), recall/latency sweeps | `pg/<ds>.csv` |

Stock pgvector `ivfflat`/`hnsw` run under the same small `shared_buffers` with direct I/O, so
their index pages also come from the SSD; for an all-in-memory reference, rerun
`PG_SHARED_BUFFERS=16GB scripts/31_pg_tier3.sh` (or use `21_faiss_baselines.sh`).

### What every run records

* `$RESULTS_DIR/logs/<step>_<time>.log`: the complete output of each step, headed by the commit,
  CPU, kernel, NUMA layout, config and environment overrides.
* CSVs per step with recall, latency (mean/p50/p99), QPS (1-thread, and at `THREADS`
  concurrent threads/clients for `22_eqmem` and `31_pg_tier3`), SSD reads per query, and
  **CPU instructions per query** (user mode, perf_event; per stage for faiss3tier/eqmem,
  per backend for PostgreSQL; `-1` if `perf_event_paranoid > 2`).
* **MU instructions per query** (total, refine/merge, critical path) when MU modes run:
  a separate short pass with XPTI profiling (`MU_PROF_NQ`, default 5 queries) so that the
  profiling overhead does not touch the latency numbers -> `faiss3tier/<ds>_mu.csv`,
  `pg/xpti/*/mu.csv`.

Every latency run is single-threaded, one query at a time, pinned with
`numactl --cpunodebind=$DRAM_NODE --membind=$DRAM_NODE`; only the SQ8 codes are placed on
`CXL_NODE` (`numa_alloc_onnode` in faiss3tier, the `tier3.cxl_node` region in PostgreSQL).

### Choosing α and β

From `10_recall_study.sh` (recall@10, same IVF centroids; "bound" = IVFFlat at that nprobe):

* **α** (PQ candidates) decides how close you get to the bound; it depends on PQ quality.
  SIFT with PQ16: α = 200 is within 0.004 of the bound at nprobe 32 and 64.
  GloVe with PQ20 is still 0.026 short at α = 1600, so the default here is PQ40, which is
  within 0.003 of the bound at α = 400.
* **β** (raw reads from the SSD) only has to cover SQ error: with SQ8, β = 20 (2·k)
  already equals "PQ + raw rerank of all α"; with SQ4, β = 40 to 80.
* Stage 3 issues all β reads at once (io_uring), so its latency is roughly one SSD random
  read whether β is 20 or 40; β mostly costs IOPS. Stage 1 dominates CPU instructions
  (~89% on SIFT), so the fastest point at a target recall is the smallest nprobe that
  reaches it, with α at the knee above and β = 20 (SQ8).

The default sweep points in `20_faiss3tier.sh` and `31_pg_tier3.sh` follow this; set
`POINTS="nprobe:alpha:beta ..."` to change them.

## Before the first run on a CXL server

`run_all.sh` starts with `00_check_system.sh` and stops if any check fails. Every step also
refuses to run without a CXL node, so no step can silently produce non-CXL numbers.
`ALLOW_NO_CXL=1` lets a machine without CXL use its remote socket instead (for trying the
package out only; those numbers are not CXL numbers).

What a good check looks like (CXL memory as node 2 here):

```
== NUMA nodes
node cpus                         memory  distances
   0 0-31                         251.5G  [10, 21, 14]
   1 32-63                        251.9G  [21, 10, 24]
   2 -                            128.0G  [14, 24, 10]  <- CPU-less (CXL memory?)
DRAM_NODE=0  CXL_NODE=2
O_DIRECT: ok
node 0: sequential read ... GB/s from CPUs of node 0
node 2: sequential read ... GB/s from CPUs of node 0     (lower than node 0)
SQ-style allocation on CXL_NODE=2: pages on node(s) [2]
CHECK: OK (DRAM_NODE=0, CXL_NODE=2)
```

Pick `DRAM_NODE` as the socket the CXL device is attached to (smallest distance to the CXL
node), e.g. `DRAM_NODE=0` above.

### Check failed: what to do

| `00_check_system.sh` says | cause | fix |
|---|---|---|
| `ERROR: no CPU-less NUMA node (CXL memory) found` | CXL memory is not online as system RAM (devdax mode, no region, or kernel without CXL support) | [Bringing CXL memory online](#bringing-cxl-memory-online) |
| `FAIL: DRAM_NODE == CXL_NODE` | wrong `DRAM_NODE`/`CXL_NODE` | set both by hand: `DRAM_NODE=0 CXL_NODE=2 scripts/run_all.sh` |
| `NOTE: CXL_NODE=N has CPUs` | `CXL_NODE` points to a socket, not to CXL memory | set `CXL_NODE` to the CPU-less node |
| `FAIL: node N: allocation failed` | the container may not use that node (cgroup cpuset) or lacks `SYS_NICE` | run with `--cap-add SYS_NICE`; inside the container `cat /sys/fs/cgroup/cpuset.mems.effective` must list the CXL node; on the host remove any `--cpuset-mems` / systemd `AllowedMemoryNodes` restriction |
| `SQ-style allocation ... pages on node(s) [x]` with x != CXL node | the CXL node is full or its memory is offline / not movable | `numactl -H` (free memory of the node), [online the memory blocks](#bringing-cxl-memory-online) |
| `FAIL: ... overlayfs` | `/data` is inside the container image | [mount an SSD directory](#the-data-directory-ssd) with `-v /ssd/dir:/data` |
| `FAIL: O_DIRECT` | file system without direct I/O (tmpfs, overlayfs, some network/FUSE file systems) | put `/data` on ext4 or xfs on a local NVMe SSD |
| `perf_event_paranoid=3` or `4` (no FAIL, but CPU instruction columns are `-1`) | the host forbids perf counters | on the host: `sudo sysctl kernel.perf_event_paranoid=2` |

### Bringing CXL memory online

All commands run **on the host** (not in the container), as root. Tools: `cxl` and `daxctl`
from ndctl (Debian/Ubuntu: `sudo apt install ndctl daxctl cxl`; RHEL-likes: `sudo dnf install ndctl`).

1. **Firmware and kernel see the device**
   ```bash
   lspci | grep -i cxl                      # the CXL device(s)
   sudo cxl list -M                         # memory devices (mem0, ...)
   grep -E 'CONFIG_CXL_(BUS|PCI|MEM|REGION)|CONFIG_DEV_DAX_KMEM' /boot/config-$(uname -r)
   ```
   Nothing listed: enable CXL in the BIOS (CXL / CXL.mem, sometimes per PCIe port), and use
   a kernel with the options above (`=y` or `=m`; Linux 6.x). `sudo modprobe cxl_pci cxl_mem
   cxl_acpi kmem` if they are modules.
2. **A region exists**
   ```bash
   sudo cxl list -R                         # regions; empty -> create one
   sudo cxl list -D -d root                 # root decoders, e.g. decoder0.0
   sudo cxl create-region -t ram -d decoder0.0 -m mem0     # one device; add more memdevs to interleave
   ```
   Many BIOSes create the region themselves (then step 2 shows it already).
3. **The region is system RAM, not devdax**
   ```bash
   daxctl list                              # "mode":"devdax" -> convert
   sudo daxctl reconfigure-device --mode=system-ram dax0.0
   # if it refuses because the memory is in use or offline: add --force, then
   sudo daxctl online-memory dax0.0
   ```
   BIOS option names differ by vendor; "Specific Purpose Memory (SPM / EFI_MEMORY_SP)" makes
   the kernel expose the memory as devdax (convert as above), "system memory" onlines it at
   boot.
4. **Verify**
   ```bash
   numactl -H                               # a node with memory and no CPUs
   lsmem -o RANGE,SIZE,STATE,NODE | grep -v online   # nothing offline on that node
   ```
5. **After a reboot** steps 3-4 may be needed again. Optionally make onlining automatic:
   kernel parameter `memhp_default_state=online_movable`, or
   `echo online_movable | sudo tee /sys/devices/system/memory/auto_online_blocks` before
   `daxctl reconfigure-device`.

The default memory policy allocates from the CPU's local node first, so other processes
reach the CPU-less CXL node only when local memory runs out; `online_movable` also keeps
kernel allocations off it. The experiments place data there explicitly (`numactl`,
`numa_alloc_onnode`), and `00_check_system.sh` verifies that the pages land there.

### The data directory (SSD)

`/data` holds datasets (~3 GB raw), indexes, the PostgreSQL cluster and results (~30 GB in
total). The raw-vector tier is read from it with O_DIRECT, so it must be a **local NVMe SSD**
with ext4 or xfs, ideally not the OS disk (OS I/O would disturb stage-3 latency).

1. **Find a disk**
   ```bash
   lsblk -o NAME,SIZE,MODEL,FSTYPE,MOUNTPOINTS
   ```
   - An NVMe SSD that is already mounted (e.g. `/mnt/nvme1`): just use a directory on it,
     skip to step 3.
   - An empty, unmounted NVMe SSD: step 2. **On a shared server, make sure nobody uses the
     disk** (no file system, no mount point, ask the administrator); step 2 erases it.
2. **Create a file system and mount it** (erases `/dev/nvme1n1`; check the name twice)
   ```bash
   sudo mkfs.ext4 /dev/nvme1n1
   sudo mkdir -p /mnt/ssd && sudo mount /dev/nvme1n1 /mnt/ssd
   echo "UUID=$(sudo blkid -s UUID -o value /dev/nvme1n1) /mnt/ssd ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab
   ```
3. **A directory you own, bind-mounted into the container**
   ```bash
   sudo mkdir -p /mnt/ssd/tier3data && sudo chown $(id -u):$(id -g) /mnt/ssd/tier3data
   docker build -f docker/Dockerfile --build-arg UID=$(id -u) -t tier3-cxl .
   docker run --rm -it --cap-add SYS_NICE --security-opt seccomp=unconfined --shm-size 16g \
       -v /mnt/ssd/tier3data:/data tier3-cxl
   ```
   Build the image with your `UID` so files written to `/data` belong to you; otherwise they
   belong to uid 1000 on the host and you may not be able to delete them without sudo.
4. **Verify inside the container**: `df -hT /data` shows ext4/xfs on `/dev/nvme...` (not
   `overlay`), and `00_check_system.sh` prints `O_DIRECT: ok`.

The page cache is not involved in stage 3 (O_DIRECT; PostgreSQL uses `debug_io_direct=data`),
so no cache dropping is needed between runs.

## Docker notes

* `/data` must be a bind mount of a real SSD file system (see [The data directory](#the-data-directory-ssd)).
* `--security-opt seccomp=unconfined`: Docker's default seccomp profile blocks io_uring, which
  faiss3tier uses for the SSD reads.
* `--cap-add SYS_NICE` lets `numactl`/`mbind` place memory on any node; `--shm-size` is for
  PostgreSQL's dynamic shared memory.
* Build args: `--build-arg FAISS_OPT_LEVEL=avx512` (default `avx2`, or `generic`),
  `--build-arg MARCH=native` (default; build on the target machine or set e.g. `x86-64-v3`).
* Host instruction counts in faiss3tier output need `perf_event_paranoid <= 2` on the host.

## XCENA MU offload (optional)

The pxl SDK is not redistributed here. On a host with the SDK installed:

```bash
mkdir -p docker/xcena_sdk && cp -a /usr/local/include docker/xcena_sdk/ && cp -a /usr/local/lib docker/xcena_sdk/
docker build -f docker/Dockerfile --build-arg TIER3_MU=1 -t tier3-cxl-mu .
docker run ... --privileged tier3-cxl-mu         # device access
MODES=cpu,par,par_tm scripts/20_faiss3tier.sh     # faiss3tier, stage 2 on the MUs
OFFLOAD=off,par,par_tm scripts/31_pg_tier3.sh     # PostgreSQL, tier3.offload
```

The MU kernel source is `mu_kernel/mu_sq.cpp`; build `mu_kernel/mu_kernel.mubin` with the SDK's
MU toolchain (`mu_kernel/build.sh`, links the SDK's MU runtime, so the binary is not shipped). Modes: `par` = data-parallel distance
tasks + merge kernel, `par_tm` = same with an in-kernel tree merge.

## Layout

```
docker/Dockerfile        Ubuntu 24.04, PostgreSQL 18.4, FAISS (pinned), OpenBLAS, pgvector+tier3, benchmarks
pgvector_tier3/          pgvector 0.8.4 + src/tier3*.c (access methods), src/tier3mu.cpp (MU offload)
bench/                   rerank_recall.cpp, faiss3tier.cpp, faiss_bench.cpp
mu_kernel/               MU kernels (stage 2 on the CXL device)
scripts/                 numbered experiment steps, config.env
```

## Licenses

pgvector is under the PostgreSQL License (`pgvector_tier3/LICENSE`); the tier3 additions follow
the same license. FAISS (MIT) and PostgreSQL are downloaded at build time. Datasets are
downloaded from the public VectorDBBench bucket (SIFT: INRIA TEXMEX, GloVe: Stanford NLP).
