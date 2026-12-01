#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Aryalleh (https://github.com/Aryalleh)
# Required Notice: keep this header in all copies. Noncommercial use only; see LICENSE and NOTICE. [id: 031525c4-56a0-460e-ad6c-12e74f1e99e1]
# Launch Mahsa with the GPU library path set.
#
# On WSL, llama.cpp must load the driver's libcuda from /usr/lib/wsl/lib; a
# conflicting libcuda from the CUDA toolkit otherwise shadows it and llama.cpp
# silently falls back to CPU (very slow). Running through this script guarantees
# the GPU is used. Just run:  bash run.sh
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH}
exec python3 main.py "$@"
