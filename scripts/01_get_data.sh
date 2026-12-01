#!/bin/bash
# Download the datasets (VectorDBBench public parquet files) and convert them to
#   $DATA_DIR/<name>/base.fbin  query.fbin  gt.bin (exact top-100, uint32)
# usage: 01_get_data.sh [sift] [glove]     (default: $DATASETS)
source "$(dirname "$0")/common.sh"
URL=${DATASET_URL:-https://assets.zilliz.com/benchmark}

for name in ${@:-$DATASETS}; do
    case $name in
        sift)  src=sift_small_500k ;;   # SIFT 500k, 128-d, L2
        glove) src=glove_medium_1m ;;   # GloVe 1M, 200-d, cosine
        *) echo "unknown dataset $name" >&2; exit 1 ;;
    esac
    raw=$DATA_DIR/raw/$src
    mkdir -p "$raw"
    for f in train test; do
        if [ ! -s "$raw/$f.parquet" ]; then
            log "download $src/$f.parquet"
            curl -fsSL --retry 3 -o "$raw/$f.parquet.part" "$URL/$src/$f.parquet"
            mv "$raw/$f.parquet.part" "$raw/$f.parquet"
        fi
    done
    log "convert $name"
    python3 "$HERE/prepare_data.py" "$raw" "$DATA_DIR/$name" $([ "$name" = glove ] && echo --normalize)
done
