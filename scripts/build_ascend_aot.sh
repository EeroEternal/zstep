#!/usr/bin/env bash
# Copyright (c) 2026 zstep Contributors
# SPDX-License-Identifier: MIT
#
# Build and ABI-audit the self-contained Ascend C AOT operator + thin aclrt
# runtime library (`libzstep_ascend_ops.so`).
#
# Compiling against the oldest target baseline CANN (e.g., CANN 9.1.0) produces
# a single forward-compatible `.so` that runs on both baseline and newer CANN
# runtimes with zero `aclnn` (`libopapi.so`), zero `HCCL` (`libhccl.so`), and
# zero `torch_npu` / `libtorch` linkage.
#
# Usage:
#   ./scripts/build_ascend_aot.sh [--soc Ascend910_9392] [--cann /usr/local/Ascend/cann]
#                                 [--build-dir PATH] [--install-prebuilt] [--clean]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CSRC_DIR="${REPO_ROOT}/worker/zstep_worker/kernels_ascend/csrc"
PREBUILT_DIR="${REPO_ROOT}/worker/zstep_worker/kernels_ascend/prebuilt"

SOC_VERSION="${SOC_VERSION:-Ascend910_9392}"
CANN_ROOT="${ASCEND_HOME_PATH:-}"
BUILD_DIR=""
INSTALL_PREBUILT=0
CLEAN=0
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo python3)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            SOC_VERSION="$2"
            shift 2
            ;;
        --cann)
            CANN_ROOT="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --jobs|-j)
            JOBS="$2"
            shift 2
            ;;
        --install-prebuilt)
            INSTALL_PREBUILT=1
            shift
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${CANN_ROOT}" ]]; then
    for cand in /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit/latest; do
        if [[ -d "${cand}" ]]; then
            CANN_ROOT="${cand}"
            break
        fi
    done
fi

if [[ -z "${CANN_ROOT}" || ! -d "${CANN_ROOT}" ]]; then
    echo "ERROR: CANN toolkit root not found (set --cann or ASCEND_HOME_PATH)" >&2
    exit 1
fi

if [[ -z "${BUILD_DIR}" ]]; then
    BUILD_DIR="${CSRC_DIR}/build"
fi

if [[ "${CLEAN}" -eq 1 ]]; then
    rm -rf "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}"

echo "[zstep-aot] SOC_VERSION=${SOC_VERSION}"
echo "[zstep-aot] CANN_ROOT=${CANN_ROOT}"
echo "[zstep-aot] BUILD_DIR=${BUILD_DIR}"

cmake -B "${BUILD_DIR}" -S "${CSRC_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_ROOT}" \
    -DASCEND_PYTHON_EXECUTABLE="${PYTHON_BIN}"

cmake --build "${BUILD_DIR}" -j "${JOBS}"

SO_PATH="${BUILD_DIR}/libzstep_ascend_ops.so"
if [[ ! -f "${SO_PATH}" ]]; then
    echo "ERROR: expected output missing: ${SO_PATH}" >&2
    exit 1
fi

echo "[zstep-aot] Built $(ls -lh "${SO_PATH}" | awk '{print $5}') -> ${SO_PATH}"

if command -v readelf >/dev/null 2>&1; then
    NEEDED="$(readelf -d "${SO_PATH}" | grep '(NEEDED)' || true)"
    echo "[zstep-aot] ELF DT_NEEDED audit:"
    echo "${NEEDED}"
    FORBIDDEN_RE='libopapi\.so|libnnopbase\.so|libhccl\.so|libtorch|libtorch_npu|libcann_ops'
    if echo "${NEEDED}" | grep -Eq "${FORBIDDEN_RE}"; then
        echo "ERROR: forbidden high-level dependency detected in ${SO_PATH}!" >&2
        exit 1
    fi
    echo "[zstep-aot] ELF hygiene PASS (zero aclnn/opapi/hccl/torch_npu linkage)"
fi

if [[ "${INSTALL_PREBUILT}" -eq 1 ]]; then
    mkdir -p "${PREBUILT_DIR}"
    SAFE_SOC="$(echo "${SOC_VERSION}" | tr -c 'A-Za-z0-9_.-' '_')"
    OUT_SO="${PREBUILT_DIR}/libzstep_ascend_ops_${SAFE_SOC}.so"
    cp -f "${SO_PATH}" "${OUT_SO}"
    echo "[zstep-aot] Installed prebuilt artifact -> ${OUT_SO}"
fi
