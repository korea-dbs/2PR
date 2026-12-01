#!/bin/bash
# Build mu_kernel.mubin with the XCENA SDK's MU toolchain (host or SDK container).
set -euo pipefail
cd "$(dirname "$0")"
export MU_LIB_PATH=${MU_LIB_PATH:-/usr/local/mu_library/mu}
source "$MU_LIB_PATH/script/min_llvm_version_env.sh"
export MU_LLVM_PATH=/usr/local/mu_library/mu_llvm/$XCENA_LLVM_VERSION/$MU_REVISION/
rm -rf build && mkdir build && cd build
cmake .. -G "${GENERATOR:-Unix Makefiles}" && cmake --build .
ls -la ../mu_kernel.mubin
