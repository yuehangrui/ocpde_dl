#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON:-python}"

"$python_bin" gen_mg_resolutions.py --resolutions 64 128
"$python_bin" data_gen/regenerate_all.py --resolution 64 --seed 42
"$python_bin" data_gen/regenerate_all.py --resolution 128 --seed 43
"$python_bin" compare.py
"$python_bin" eval_table.py
