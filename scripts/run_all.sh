#!/bin/bash
# Everything, in order. Each step can also be run on its own.
source "$(dirname "$0")/common.sh"
"$HERE/00_check_system.sh"
"$HERE/01_get_data.sh"
"$HERE/10_recall_study.sh"
"$HERE/20_faiss3tier.sh"
"$HERE/21_faiss_baselines.sh"
"$HERE/22_eqmem.sh"
"$HERE/31_pg_tier3.sh"
log "done; results in $RESULTS_DIR"
