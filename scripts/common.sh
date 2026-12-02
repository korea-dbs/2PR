# Sourced by the run scripts.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
# shellcheck source=config.env
source "$HERE/config.env"
BENCH=${BENCH:-$ROOT/bench}

resolve_cxl_node() {
    if [ "$CXL_NODE" = auto ]; then
        CXL_NODE=$(python3 "$HERE/numa_nodes.py" --cxl)
        if [ "$CXL_NODE" = none ]; then
            if [ "${ALLOW_NO_CXL:-0}" != 1 ]; then
                echo "ERROR: no CPU-less NUMA node (CXL memory) found. Online the CXL memory as system RAM" >&2
                echo "       (daxctl reconfigure-device --mode=system-ram ...), or set CXL_NODE=<node>." >&2
                echo "       ALLOW_NO_CXL=1 uses the remote socket instead (testing only)." >&2
                exit 1
            fi
            echo "WARNING: no CPU-less NUMA node found; ALLOW_NO_CXL=1: using the remote socket node (not CXL)" >&2
            CXL_NODE=$(python3 "$HERE/numa_nodes.py" --remote "$DRAM_NODE")
        fi
    fi
    export CXL_NODE
}

dataset_vars() {  # dataset_vars sift|glove -> D, NLIST, PQ_M
    D=$DATA_DIR/$1
    case $1 in
        sift)  NLIST=$SIFT_NLIST;  PQ_M=$SIFT_PQ_M ;;
        glove) NLIST=$GLOVE_NLIST; PQ_M=$GLOVE_PQ_M ;;
        *) echo "unknown dataset $1" >&2; exit 1 ;;
    esac
    [ -f "$D/base.fbin" ] || { echo "$D/base.fbin missing: run scripts/01_get_data.sh $1" >&2; exit 1; }
}

log() { echo "[$(date +%T)] $*" >&2; }
mkdir -p "$RESULTS_DIR/logs"

# Every script keeps its complete output (stdout + stderr) in
# $RESULTS_DIR/logs/<script>_<time>.log, headed by the run environment.
if [ -z "${TIER3_LOG_ACTIVE:-}" ]; then   # per process (not exported): run_all.sh and each step get a log
    TIER3_LOG_ACTIVE=1
    LOGF=$RESULTS_DIR/logs/$(basename "$0" .sh)_$(date +%Y%m%d_%H%M%S).log
    exec > >(tee -a "$LOGF") 2>&1
    {
        echo "### $(basename "$0") $*"
        echo "### started $(date -Is) on $(hostname)"
        echo "### repo $(cat "$ROOT/VERSION" 2>/dev/null || git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
        echo "### cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) cpus, kernel $(uname -r)"
        echo "### config: DATA_DIR=$DATA_DIR DRAM_NODE=$DRAM_NODE CXL_NODE=$CXL_NODE DATASETS=\"$DATASETS\" LAT_NQ=$LAT_NQ THREADS=\"${THREADS:-}\""
        env | grep -E '^(POINTS|T3_POINTS|BASE_|MODES|OFFLOAD|PLACE|SQ_BITS|NPROBES|ALPHAS|BETAS|EFS|EQMEM_NQ|MU_PROF_NQ|CLIENTS)=' | sed 's/^/### env /' || true
        numactl -H 2>/dev/null | sed 's/^/### numa /'
        echo "### perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null) (<= 2 needed for CPU instruction counts)"
    }
fi
