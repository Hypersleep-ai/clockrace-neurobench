"""Mackey-Glass: fetch the official series, fit and forecast, score with NeuroBench's SMAPE.

    python -m clockrace_neurobench.mackey_glass.run --stage fetch
    python -m clockrace_neurobench.mackey_glass.run --stage fit --tau 17 --repeats 0-29 --seeds 0,1,2 --tag mg17
    python -m clockrace_neurobench.mackey_glass.run --stage score --tag mg17
    python -m clockrace_neurobench.mackey_glass.run --stage infer --from mg17 --tag mg17_infer   (forecasts from saved weights)

The defaults are the configuration of the reported result: three forecasters per repeat, each running 16 streams with feedback
noise 0.003 (mode s16n0.003), the forecast the mean of the 48 streams. Mode 'single' (one noiseless stream per forecaster) is
computed beside it. Development runs use --mode dev on other delays (tau 18 and 19); --mode dev refuses tau 17.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import resource
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import member as M

RESULTS = Path(os.environ.get('MG_RESULTS', Path(__file__).resolve().parents[3]/'results/mackey_glass'))
ARCHIVE_URL = ('https://huggingface.co/datasets/NeuroBench/mackey_glass/resolve/'
               '0940feefb81e1ed7de10d9823ba838b35776267a/data.tar.gz')
ARCHIVE_SHA256 = '5e7c2b62a5135b744e7b49f103f58a2d74c70fe2dae67890cd5f93a6110fdf7c'
SERIES_SHA256 = {17: '5a38b38eca91667c120a3fbbe1a27859ef6071c521a03753ef1cace39d3ce745',
                 18: 'f43853cdd3e862c30b0836e07a57a438a6f415d8f0afa91ab850f9a6d84d298b',
                 19: '1de21d6bf519d0286b618b3563a60f00e220e641815b491d1d524eacd6f67afd'}
COUNTED_MODE = 's16n0.003'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_fetch(a):
    """Download the NeuroBench Mackey-Glass archive at its pinned revision and check every byte by SHA-256."""
    M.DATA.mkdir(parents=True, exist_ok=True)
    blob = urllib.request.urlopen(ARCHIVE_URL, timeout=120).read()
    if hashlib.sha256(blob).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit('archive SHA-256 differs from the pinned revision')
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.startswith('data/mg_') and m.name.endswith('.npy'):
                (M.DATA/Path(m.name).name).write_bytes(tf.extractfile(m).read())
    for tau, digest in SERIES_SHA256.items():
        if sha256(M.DATA/f'mg_{tau}.npy') != digest:
            raise SystemExit(f'mg_{tau}.npy SHA-256 differs')
    print(json.dumps(dict(data=str(M.DATA), series=sorted(SERIES_SHA256))))


def smape_official(pred, target):
    """NeuroBench's SMAPE class, fed as the harness feeds it: float64 tensors of shape [750, 1]."""
    import torch
    from neurobench.metrics.workload import SMAPE
    p = torch.as_tensor(np.asarray(pred, np.float64)).reshape(-1, 1)
    y = torch.as_tensor(np.asarray(target, np.float64)).reshape(-1, 1)
    return float(SMAPE()(None, p, (None, y)))


def save(tag, rows, with_models):
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS/f'{tag}.streams.npz', **{f"t{r['tau']}_r{r['repeat']}_s{r['seed']}_{m}": p.astype(np.float64)
                                                       for r in rows for m, p in r['streams'].items()})
    if with_models:
        arrays = {}
        for r in rows:
            key = f"t{r['tau']}_r{r['repeat']}_s{r['seed']}"
            for k, v in r['state'].items():
                arrays[f'{key}/{k}'] = v
            arrays[f'{key}/_scale'] = np.array([r['sdelta'], r['mu'], r['sd']], np.float64)
        np.savez_compressed(RESULTS/f'{tag}.models.npz', **arrays)


def record(a, rows, c, seeds, taus, repeats, stage, extra):
    res = dict(tag=a.tag, stage=stage, mode=a.mode, member_config=c, seeds=seeds, taus=taus, repeats=repeats, modes=a.modes,
               parameters=rows[0]['params'], buffers=rows[0]['buffers'],
               cost=M.deployed_cost(c, a.modes, len(seeds), rows[0]['params'], rows[0]['buffers']),
               fits=[dict(tau=r['tau'], repeat=r['repeat'], seed=r['seed'], wall_s=r['wall_s'], **r['info']) for r in rows],
               machine=dict(platform=platform.platform(), cpus=sorted(os.sched_getaffinity(0))),
               peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               peak_rss_children_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, **extra)
    (RESULTS/f'{a.tag}.json').write_text(json.dumps(res, indent=1) + '\n')


def stage_fit(a):
    if (RESULTS/f'{a.tag}.json').exists():
        raise SystemExit('the tag exists; choose a new one')
    taus, repeats, seeds = M.parse_list(a.tau), M.parse_list(a.repeats), M.parse_list(a.seeds)
    if a.mode == 'dev' and 17 in taus:
        raise SystemExit('development runs use other delays than 17')
    c = M.member_cfg(a)
    workers = a.workers or len(os.sched_getaffinity(0))
    t0 = time.time()
    rows = M.run_pool([(tau, r, s, c, a.mode, a.modes) for tau in taus for r in repeats for s in seeds], M.window_task, workers,
                      lambda d: print(json.dumps({k: v for k, v in d.items() if k not in ('streams', 'state')}), flush=True))
    save(a.tag, rows, with_models=True)
    record(a, rows, c, seeds, taus, repeats, 'fit', dict(wall_s=round(time.time() - t0, 1)))
    print(json.dumps(dict(tag=a.tag, fits=len(rows), wall_s=round(time.time() - t0, 1))))


def stage_infer(a):
    src = json.loads((RESULTS/f'{a.src}.json').read_text())
    z = np.load(RESULTS/f'{a.src}.models.npz')
    c = src['member_config']
    states = {}
    for key in z.files:
        w, name = key.split('/', 1)
        states.setdefault(w, {})[name] = z[key]
    tasks = []
    for w, st in sorted(states.items()):
        tau, rep, seed = (int(x[1:]) for x in w.split('_'))
        sc = st.pop('_scale')
        tasks.append((tau, rep, seed, c, a.mode, a.modes, st, float(sc[0]), float(sc[1]), float(sc[2])))
    workers = a.workers or len(os.sched_getaffinity(0))
    t0 = time.time()
    rows = M.run_pool(tasks, M.infer_task, workers, lambda d: print(json.dumps({k: v for k, v in d.items() if k not in ('streams', 'state')}),
                                                                    flush=True))
    save(a.tag, rows, with_models=False)
    record(a, rows, c, src['seeds'], src['taus'], src['repeats'], 'infer', dict(source=a.src, wall_s=round(time.time() - t0, 1)))


def stage_score(a):
    """Per repeat, the forecast is the mean of all streams of the given mode over the seeds; the score is NeuroBench's SMAPE of
    its 750 forecasts, averaged over the repeats."""
    rec = json.loads((RESULTS/f'{a.tag}.json').read_text())
    z = np.load(RESULTS/f'{a.tag}.streams.npz')
    out = {}
    for mode in [m for m, _, _ in M.parse_modes(rec['modes'])]:
        per = []
        for tau in rec['taus']:
            for r in rec['repeats']:
                y = M.official_slice(tau, r, rec['mode'])[M.TRAIN + 1:]
                pooled = np.concatenate([z[f't{tau}_r{r}_s{s}_{mode}'] for s in rec['seeds']], 0)
                ens = M.combine(pooled, 'mean')
                per.append(dict(tau=tau, repeat=r, smape=smape_official(ens, y), smape_float64=M.smape_np(ens, y),
                                members=[M.smape_np(M.combine(z[f't{tau}_r{r}_s{s}_{mode}'], 'mean'), y) for s in rec['seeds']]))
        out[mode] = dict(smape_mean=float(np.mean([p['smape'] for p in per])), repeats=per,
                         member_mean=float(np.mean([np.mean(p['members']) for p in per])))
    (RESULTS/f'{a.tag}.score.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({m: round(v['smape_mean'], 4) for m, v in out.items()}))


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=('fetch', 'fit', 'infer', 'score'))
    ap.add_argument('--tag', default='')
    ap.add_argument('--from', dest='src', default='')
    ap.add_argument('--mode', choices=('dev', 'official'), default='official')
    ap.add_argument('--tau', default='17')
    ap.add_argument('--repeats', default='0-29')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--modes', default=f'{COUNTED_MODE},single')
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--taps', type=int, default=8)
    ap.add_argument('--taus-steps', default='4,16')
    ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--levels', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--race-window', type=int, default=24)
    ap.add_argument('--k-frac', type=float, default=0.25)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--noise', type=float, default=0.003)
    ap.add_argument('--warm', type=int, default=32)
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)
    if a.stage != 'fetch' and (not a.tag or Path(a.tag).name != a.tag):
        raise SystemExit('--tag NAME is required (a bare name)')
    dict(fetch=stage_fetch, fit=stage_fit, infer=stage_infer, score=stage_score)[a.stage](a)


if __name__ == '__main__':
    main()
