# ClockRace on NeuroBench: reproduction code

See [Hypersleep.ai](https://hypersleep.ai/) for current results.

This repository reproduces our results on three NeuroBench tasks (Yik et al., Nature Communications 16, 2025) and on the
THU-EACT-50-CHL event-camera action benchmark. One kind of model runs through all of them: event-driven race models, in which
each step of a stream races its own recent past (every candidate step competes at a rate set by its content and by a learned
clock for its distance in time), and only a fixed share of each refiner's units fires. Each directory under `entries/` runs
every step of one result with the settings of the runs that produced it.

## Results

| Task | Our result | Strongest public comparison (as of) | Entry |
|---|---|---|---|
| Keyword few-shot class-incremental learning (NeuroBench) | **94.18%** session-average accuracy (three seeds, SD 0.27) | 89.27%, M5 ANN (30 November 2026) | `entries/keyword_fscil` |
| Primate reaching (NeuroBench motor prediction) | **0.7139** six-session R² (three decoders averaged) | 0.698, bigRSNN (30 November 2026) | `entries/primate_reaching` |
| Mackey-Glass, tau 17 (NeuroBench chaotic function prediction) | 11.59 sMAPE over 30 repeats (lower is better) | [2.93, Gaussian kernel ridge](https://github.com/NeuroBench/neurobench/pull/284) (21 December 2026) | `entries/mackey_glass` |
| THU-EACT-50-CHL event-camera action recognition | **76.53%** top-1 (three seed triplets) | 73.85%, CGSSN, CHL data only (30 November 2026) | `entries/event_camera` |

ClockRace leads the dated comparisons on keywords, primate reaching and THU-EACT-50-CHL.
A newer forecast has lower error on Mackey-Glass. The paper also reports DVS128 Gesture, where other models score higher.
Each reported model was evaluated once on its test data. The sections below disclose earlier reads by other models of ours.

## Keyword few-shot class-incremental learning

**94.18% session-average accuracy** (mean of three seeds: 94.18, 94.50 and 93.85%; population SD 0.27) on NeuroBench's Keyword
FSCIL task, against 89.27% for the M5 ANN, the leaderboard's best entry and the strongest published result on this protocol
as of 30 November 2026. The network learns 100 keywords of five languages, then 100 new keywords of ten other languages, five
examples each, in ten sessions, and is scored after every session on every keyword seen so far.

| Model | Session 0 (100 classes) | Final session (200 classes) | Session average | New-class accuracy, mean over sessions |
|---|---:|---:|---:|---:|
| This model | 98.61% | 90.88% | **94.18%** | 84.80% |
| M5 ANN (leaderboard) | 97.09% (trained readout); 94.72% (prototype readout, as its sessions use) | about 85.0% (paper figure) | 89.27% | 79.61% |
| SNN-CL2N (leaderboard) | 93.48% | 81.86% | 86.93% | |

Session 0 is read with the readout the sessions use: ours and SNN-CL2N's are prototype readouts; the leaderboard's 97.09% for M5 is
its trained readout, and its prototype readout reads 94.72%. The accuracy of the 100 base keywords falls 0.32 points over the ten
sessions. In NeuroBench's own harness (session 0, batch
size 1, three-seed mean): footprint 2.41 MB, connection sparsity 0.022, activation sparsity 0.780, 6.65E7 dense and 4.27E7
effective multiply-accumulates per clip, 0 accumulates. The harness counts operations in Linear and Conv layers only; the race
arithmetic adds 3.56M multiply-accumulates per clip (query-key scores and value delivery).

**The model** (`src/clockrace_neurobench/keyword_fscil/`):
- *Event channels.* From the 64-band log-mel of the clip (10 ms frames), per band and frame: the level above a floor 60 dB below
  the clip's loudest cell, and the crossings of 3-dB level steps since the previous frame, up and down in separate channels. A
  band whose level does not change emits no crossing.
- *Network.* A convolutional encoder along the band axis, shared by the frames; four race levels in which each frame races
  itself and up to 100 earlier frames, with a learned clock per head and lag; each level followed by a k-winner refiner (a
  quarter of its units fire). The clip embedding is the mean of the final states of its valid frames.
- *Base training.* A cosine class race on the embedding minus a running-mean centre. Every batch of 64 clips gets 16 virtual
  words: the first 35-65% of a word of one class joined to the last 35-65% of a word of another. Each of 100 extra class keys
  owns one ordered pair of classes and is trained on its virtual words in the same race; these keys are dropped after base
  training.
- *Sessions.* A new keyword's class key is P mu (bias -mu P mu / 2): mu the mean of its five example embeddings, centred on the
  base training mean and normalized; P the inverse of the base classes' shared within-class covariance, shrunk towards a scaled
  identity. The network and every earlier class key stay unchanged.

Selection used pseudo-incremental sessions over held-out base languages only (base training and validation clips); the
official test material was read once. Decoding uses ffmpeg's libopus decoder; NeuroBench's loader uses torchaudio (largest
waveform difference 6.1e-4 on a check of 100 clips, the same class on all 100).

The three networks of the reported result are in `checkpoints/keyword_fscil/` (`kw_s0.pt`, `kw_s1.pt`, `kw_s2.pt`; SHA-256 in
`SHA256SUMS`), with the same tensors as the fits that produced it. To evaluate one without training, from the repository root:

```
export PYTHONPATH=src
python -m clockrace_neurobench.keyword_fscil.run --stage fetch
python -m clockrace_neurobench.keyword_fscil.run --stage cache --which dev
python -m clockrace_neurobench.keyword_fscil.run --stage cache --which eval
mkdir -p results/keyword_fscil && cp checkpoints/keyword_fscil/kw_s0.pt results/keyword_fscil/kw_s0.pt
python -m clockrace_neurobench.keyword_fscil.run --stage evaluate --seed 0 --tag kw_s0
```

## Primate reaching

**0.7139 six-session R²** on NeuroBench's non-human-primate motor prediction (fingertip velocity decoded from motor-cortex
spikes every 4 ms), from three decoders per session averaged in velocity, each fitted on its own session's first 75% of
reaches. This is ahead of 0.698 ± 0.002 for bigRSNN (Liu et al., BioCAS 2024), the strongest published decoder selected on
validation data, as of 30 November 2026, and above every row of the NeuroBench table. The table's top row, AEGRU (0.71), chose
its input window on the test sets; its organizer-verified score is 0.6982. bigRSNN pretrains on 40 sessions, the six benchmark
sessions among them; our decoders see only their own session.

| Session | indy 0622 | indy 0630 | indy 0131 | loco 0210 | loco 0215 | loco 0301 | Six-session |
|---|---:|---:|---:|---:|---:|---:|---:|
| This model (three decoders) | 0.8248 | 0.6678 | 0.7752 | 0.6852 | 0.5712 | 0.7590 | **0.7139** |
| bigRSNN | 0.7697 | 0.5848 | 0.7717 | 0.6981 | 0.6287 | 0.7340 | 0.6978 |

Single decoders average 0.6932. Each session's test block is streamed once from a fresh state. An earlier, different model of
ours read each session's test block once in October 2026, and one session's (indy_20170131_02) ten more times; without that
session the five-session mean is 0.7016, against 0.6831 for bigRSNN. This model was selected on the validation blocks only. Work per 4-ms bin
for the three decoders: 843,391 effective multiply-accumulates in Linear layers and 159,120 in the race arithmetic; footprint
4.06 MB (Indy) and 4.51 MB (Loco) in float32. NeuroBench's harness figures are in `entries/primate_reaching/harness.json`.

**The model** (`src/clockrace_neurobench/primate_reaching/`): per channel the bin's spike and exponential traces of it at 16, 64
and 256 ms, starting at the channel's training mean rate; a linear encoder (standardization folded in) to 96 dimensions; four
race levels in which each bin races itself and the 64 preceding bins, with a learned clock per head and lag, each followed by a
k-winner refiner (48 of 192 units fire); a linear velocity readout at every bin.

## Mackey-Glass

Our forecasters average **11.59 sMAPE** over the 30 overlapping NeuroBench windows at tau 17. Lower is better.
The errors range from 8.14 to 20.47. Each fit uses 750 training points and then feeds back its own predictions for 750 steps.

On 15 December 2026, [NeuroBench PR 284](https://github.com/NeuroBench/neurobench/pull/284) reported **2.93 sMAPE**
with Gaussian kernel ridge regression. It has lower error in all 30 windows. Each fit uses two chronological validation
folds within its training data. The author reports earlier screening of other model families on these public windows.

The strongest comparison we found by 30 November 2026 was 14.14 for a (64, 64) ReLU MLP selected on held-out data
([2026 paper](https://doi.org/10.1088/2634-4386/aeac81)). The leaderboard's LSTM (13.37) and ESN (14.79) used
hyperparameters chosen on the tau-17 evaluation series itself (NeuroBench paper, Methods).
[PR 283](https://github.com/NeuroBench/neurobench/pull/283) reports 0.0215 using the form of the generating equation.
We compare it separately because the other models receive samples alone. Both submissions were open on 21 December 2026.

Per repeat, three forecasters each run 16 streams; each stream feeds back its own forecast plus Gaussian noise of s.d. 0.003
(in units of the series' s.d.), and the forecast is the mean of the 48 streams. The same three forecasters with one noiseless
stream each read 13.08 at a footprint of 494,172 B. Work per predicted point: 1,294,848 effective multiply-accumulates in Linear
layers and 307,200 in the race arithmetic (48 forecaster steps); footprint 1.60 MB including the streams' state. NeuroBench's
harness figures are in `entries/mackey_glass/harness.json`. The configuration was chosen on the tau-18 and tau-19 series only.
An earlier, different model of ours read the tau-17 protocol once in October 2026 (sMAPE 14.84), and the decision to make this
read used that score to project the candidates' tau-17 error.

**The model** (`src/clockrace_neurobench/mackey_glass/`): the standardized current value and the seven values before it, plus
exponential traces at 4 and 16 steps; a linear encoder to 32 dimensions; four race levels in which each step races itself and the last 24 steps,
with a learned clock per head and lag, each followed by a k-winner refiner; a readout of the increment to the next value.
Training feeds four noisy copies of the 750-point series per step (noise s.d. 0.003), with the clean next value as the target.
## Event-camera action recognition: THU-EACT-50-CHL

**76.53% top-1 accuracy on the official test split** (544 clips of four people not seen in training, 50 actions), the mean of
three seed triplets (76.10, 76.29 and 77.21%). This is **ahead of the strongest published result trained on THU-EACT-50-CHL
data alone as of 30 November 2026**, CGSSN's 73.85% (IJCNN 2026), by 2.68 points, with every triplet ahead. SVG-Mamba
(Knowledge-Based Systems 2026) follows at 71.5%, EventVista (ICLR 2027 submission) at 70.40% and HoloEv-Net-Base (IJCNN 2026)
at 69.85%. Methods pretrained on other event
data form a separate class: CSTR ViT-Tiny pretrained on DailyDVS-200 reports 78.7%. Our readouts use the THU-EACT-50-CHL
training clips only.

| | Top-1 (official test) | Parameters | Work per test clip |
|---|---:|---:|---|
| Spatial readout + temporal member (three seeds each, averaged) | **76.53%** | 1.56 M (six readouts) | 688 M multiply-adds in the six readouts (dense count), plus 1.80 M neighbour reads in the front end |
| Spatial readouts alone | 71.88% | 0.45 M | |
| Temporal members alone | 68.20% | 1.11 M | |
| CGSSN (published, CHL data only) | 73.85% | not stated | |
| SVG-Mamba (published, CHL data only) | 71.5% | not stated | |
| EventVista (ICLR 2027 submission, CHL data only) | 70.40% | | |
| HoloEv-Net-Base (published, CHL data only) | 69.85% | 12.5 M | |

HoloEv-Net-Base's paper prints its work as 1.9 GFLOPs per clip.

The dataset (Gao et al., IEEE TPAMI 2023) is recorded by a 346 x 260 event camera: 18 people perform 50 everyday actions in
front of the camera from four directions; the official split trains on people 8-21 (1,786 clips) and tests on people 22-25.
The configuration was chosen by whole-subject cross-validation over the 14 training people (seven folds of two people); the
test split was read once.

### What the code does

`src/clockrace_neurobench/event_camera/chl.py` holds the front end and the two readouts; `run.py` runs the result end to end.

- **Races among neighbouring pixels.** Every event races the latest same-polarity events of the pixels within two pixels of it
  that came at most 50 ms earlier. The one of smallest lag, the neighbour that fired last (the winner), gives the orientation of the local edge; a least-squares
  plane through all candidates' times gives the motion direction (eight directions) and a speed band (split at 6,300 µs per
  pixel). On a recording the races are computed by one search over the events sorted by pixel, polarity and time.
- **Counters.** Each event increments a few counters addressed by its 16 x 16 pixel cell and its local motion: motion
  (direction, polarity, speed band), orientation and occupancy. Per 32 x 32 region and 30 ms window the dominant direction is
  taken, and a table counts how it changes. The counters enter the readouts as square-root fractions of the clip's events.
- **Per-window race maps.** The same races, tallied per 100 ms window and cell (16 motion, 4 orientation, 1 occupancy channel).
- **Spatial readout.** Two 3 x 3 convolutions over the 22 x 18 cell grid, 4 x 4 average pooling and a linear map to the 50
  classes (149,298 parameters).
- **Temporal member.** A shared convolutional encoder per window, four race levels in which each window races itself and the
  earlier windows (rates from query-key products plus a learned clock per head and lag), each followed by a k-winner refiner
  (48 of 192 units fire), and a class law per window; the clip's law is the normalised geometric mean of its windows' laws
  (369,794 parameters).
- **Training data.** Every training clip, six placement copies of it (shifts up to 50 px horizontally and 44 px vertically,
  scale up to 1.27, at least 80% of the duration kept; the races of each copy are computed afresh) and the horizontal mirrors
  of all.
- **The read.** Per seed triplet the three spatial readouts and the three temporal members are averaged within each kind, and
  the two averages with equal weight; the score is the mean over the triplets of the triplet's top-1 accuracy, with all 50
  classes as trained.

Weights are fixed after training. The fits use deterministic GPU kernels (`run.deterministic`), so a fit repeats bit for bit
on the same GPU model and software versions.

### Reproducing

`entries/event_camera/run.sh` runs every step: it checks the dataset archive and every extracted file by SHA-256
(`entries/event_camera/chl_files.sha256`), builds the training cache (6-9 minutes per quarter on four CPU cores), the test
cache, the 18 fits (about 2.5 minutes per spatial readout and 12 minutes per temporal member on one GPU, 6.9 GB peak) and the
read. `--stage cv-fold` fits one fold of the selection protocol.

Not included: the selection rounds' alternative front ends and arms, the cross-validation scoring tables, and pretraining
on other event datasets.

### DVS128 Gesture

The same construction on DVS128 Gesture (Amir et al., CVPR 2017; 128 x 128 sensor, 11 gestures) read 96.64% on the official
test split (the mean of three seed triplets). This is **behind 13 published results as of 11 December 2026**; the highest is
CGSSN's 99.92%. Its reproduction pipeline is not part of this release.

## Environment and running

Python 3.14 with the packages of `requirements.txt` (the versions of the recorded runs; `neurobench` brings the NeuroBench harness
and its loaders). The keyword entry needs `ffmpeg` with libopus. From the repository root:

```
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python tests/smoke_test.py            # every entry builds and runs on synthetic data; nothing is downloaded
bash entries/<entry>/run.sh            # every step of one result: download (checked by SHA-256), training, test read
```

Data go to `data/`, results to `results/`. Each `run.sh` names its time and memory. Training on a GPU and on a CPU gives
results that differ in floating-point rounding; the reported fits ran as each entry states.

## What the code includes, and what it does not

Included: the data preparation, the models, their training and the test evaluation of each reported result, and NeuroBench
harness runs of the saved models. Not included: the runs that chose the configurations (other arms, readouts and
selection tables), and trained weights other than the three keyword networks.

## Licence

PolyForm Noncommercial License 1.0.0 (`LICENSE`); see `NOTICE`. The datasets keep their own licences (MSWC subset CC BY 4.0;
primate reaching, Zenodo record 583331, CC BY 4.0; Mackey-Glass series CC BY 4.0; THU-EACT-50 MIT).
