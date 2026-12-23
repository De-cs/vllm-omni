#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -eo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source your CANN 9.3.0 set_env.sh first}"
bisheng -x asc -std=c++17 --npu-arch=dav-3510 -O3 -fPIC -shared \
    -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/include" \
    rows.asc -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -o libvidu_rows.so
