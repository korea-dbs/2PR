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
            echo "WARNING: no CPU-less NUMA node found; using the remote socket node instead (CXL stand-in)" >&2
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
mkdir -p "$RESULTS_DIR"
