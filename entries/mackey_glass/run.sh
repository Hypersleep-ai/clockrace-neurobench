#!/usr/bin/env bash
# Mackey-Glass (NeuroBench chaotic function prediction, tau 17): every step of the reported result.
# 90 fits (30 repeats x 3 seeds), one CPU thread each; about 160 s per fit, so about 1 h on four cores.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
python -m clockrace_neurobench.mackey_glass.run --stage fetch
python -m clockrace_neurobench.mackey_glass.run --stage fit --mode official --tau 17 --repeats 0-29 --seeds 0,1,2 \
  --modes s16n0.003,single --tag mg17
python -m clockrace_neurobench.mackey_glass.run --stage score --tag mg17
# NeuroBench's Benchmark on the saved model: footprint, sparsity, SMAPE and synaptic operations per repeat
python -m clockrace_neurobench.mackey_glass.harness --from mg17 --tau 17 --repeats 0-29 --mode s16n0.003
