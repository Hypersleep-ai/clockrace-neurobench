#!/usr/bin/env bash
# THU-EACT-50-CHL (event-camera action recognition, official split): every step of the reported result.
#
# Data: THU-EACT-50-CHL from the dataset authors (github.com/lujiaxuan0520/THU-EACT-50, MIT licence), the archive
# THU-EACT-50-CHL.zip (1,420,452,660 bytes, SHA-256 abcfe33aaeebd6040e8f4ec8dc28f78237fcce2ba413c4297b1aead1d35da6f2) from
# its Google Drive link, for example:  pip install gdown && gdown 1a5r6cw0nVX0Xe-ZzVLAhEwa9oMm4MUbS -O THU-EACT-50-CHL.zip
#
# Cost of the recorded run: the training cache 6-9 min per shard on four CPU cores (1,786 clips and six placement copies of
# each, 3 GB peak memory per shard);
# each spatial readout about 2.5 min and each temporal member about 12 min on one GPU (deterministic kernels, peak 6.9 GB).
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
mkdir -p data/thu_eact50_chl
echo "abcfe33aaeebd6040e8f4ec8dc28f78237fcce2ba413c4297b1aead1d35da6f2  THU-EACT-50-CHL.zip" | sha256sum -c -
unzip -q -o THU-EACT-50-CHL.zip -d data/thu_eact50_chl
python -m clockrace_neurobench.event_camera.run --stage verify
for k in 0 1 2 3; do
  python -m clockrace_neurobench.event_camera.run --stage cache --shard $k/4 --procs 4
done
python -m clockrace_neurobench.event_camera.run --stage test-cache --procs 4
for s in 6 7 8 9 10 11 12 13 14; do
  python -m clockrace_neurobench.event_camera.run --stage fit --member S --seed $s
  python -m clockrace_neurobench.event_camera.run --stage fit --member T --seed $s
done
python -m clockrace_neurobench.event_camera.run --stage read
