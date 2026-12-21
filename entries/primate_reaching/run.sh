#!/usr/bin/env bash
# Primate reaching (NeuroBench non-human-primate motor prediction): every step of the reported result.
# Per seed, six decoders (one per session) fitted on four CPU threads: about 25-30 minutes per monkey and seed
# (the recorded fits: 1,498-1,766 s each, peak memory 3.3-4.2 GB).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
python -m clockrace_neurobench.primate_reaching.run --stage fetch
for s in 0 1 2; do
  python -m clockrace_neurobench.primate_reaching.run --stage fit --protocol official --seed $s --tag pr_s$s
done
python -m clockrace_neurobench.primate_reaching.run --stage score --parts pr_s0,pr_s1,pr_s2 --tag pr
# NeuroBench's Benchmark on the saved decoders: footprint, sparsity, R2 and synaptic operations per session
python -m clockrace_neurobench.primate_reaching.harness --from pr_s0,pr_s1,pr_s2
