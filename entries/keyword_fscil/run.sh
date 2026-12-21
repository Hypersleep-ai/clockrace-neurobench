#!/usr/bin/env bash
# Keyword FSCIL (NeuroBench): every step of the reported result. ffmpeg with libopus must be installed.
# The fits of the reported result ran on one GPU: 46,920 steps each, 8-41 minutes; evaluation 2-3 minutes per seed.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
python -m clockrace_neurobench.keyword_fscil.run --stage fetch
python -m clockrace_neurobench.keyword_fscil.run --stage cache --which dev
python -m clockrace_neurobench.keyword_fscil.run --stage cache --which eval
for s in 0 1 2; do
  python -m clockrace_neurobench.keyword_fscil.run --stage fit --seed $s --tag kw_s$s
  python -m clockrace_neurobench.keyword_fscil.run --stage evaluate --seed $s --tag kw_s$s
done
python -m clockrace_neurobench.keyword_fscil.run --stage summary --parts kw_s0,kw_s1,kw_s2 --tag kw
