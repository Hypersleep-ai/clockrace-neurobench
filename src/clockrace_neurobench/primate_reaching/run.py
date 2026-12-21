"""Primate reaching: fetch the six sessions, fit the decoders, score the three-decoder average with NeuroBench's R2.

    python -m clockrace_neurobench.primate_reaching.run --stage fetch
    python -m clockrace_neurobench.primate_reaching.run --stage fit --protocol official --seed 0 --tag pr_s0      (and seeds 1, 2)
    python -m clockrace_neurobench.primate_reaching.run --stage score --parts pr_s0,pr_s1,pr_s2 --tag pr

--protocol official fits each session on ind_train + ind_val (the first 75% of the reaches) and streams ind_test once from a
fresh state; --protocol dev fits on ind_train and streams ind_val at eight points of training (the selection protocol). The
defaults are the configuration of the reported result. Torch uses every core the process may run on (the recorded runs: four).
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np

from . import member as M

RESULTS = Path(os.environ.get('PRIMATE_RESULTS', Path(__file__).resolve().parents[3]/'results/primate_reaching'))
SHA256 = {
    'indy_20160622_01': '7cf5f13a5014fceb50d95e369bdade97b65fa818f2deef551f40d692c671b25d',
    'indy_20160630_01': '2ca8f6b7fcfc5837bfbedd5aae16ee599872337fed099d300487d183003ef6a8',
    'indy_20170131_02': 'a55c9703ec61af9fe6757e285972b10839232482e046e7618e06bcc846ab0c24',
    'loco_20170210_03': '823bf55b6e103cc98e5a70d907acad8378ca3f86814fb92b017dcdd870b06e1c',
    'loco_20170215_02': '6cdaa3c9f6845bd3f0c31c45136f09ecc259049d1ea51fc327599c7e194a133c',
    'loco_20170301_05': 'c67b0e26d15b03dcf8606d0ba305e0603c068f4871256697ee0840a0f964e248',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def stage_fetch(a):
    """Download the six sessions with NeuroBench's own loader (Zenodo record 583331, MD5-checked by the loader) and check SHA-256."""
    from neurobench.datasets import PrimateReaching
    M.DATA.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in M.SESSIONS:
        PrimateReaching(file_path=str(M.DATA), filename=name, num_steps=1, train_ratio=0.5, bin_width=0.004,
                        biological_delay=0, remove_segments_inactive=False, download=True)
        out[name] = sha256(M.DATA/f'{name}.mat')
        if SHA256[name] and out[name] != SHA256[name]:
            raise SystemExit(f'{name}.mat SHA-256 differs')
    print(json.dumps(out))


def stage_fit(a):
    import torch
    if (RESULTS/f'{a.tag}.json').exists():
        raise SystemExit('the tag exists; choose a new one')
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, arrays, models = [], {}, {}

    def report(d):
        print(json.dumps(d), flush=True)
    for name in a.sessions.split(','):
        si = M.SESSIONS.index(name)
        if a.protocol == 'dev':
            row, preds, labels = M.fit_session(a, name, si, report)
            arrays.update(preds)
            arrays.update(labels)
        else:
            row, preds, fitted = M.fit_test_session(a, name, si, report)
            arrays.update(preds)
            for k, v in fitted['net'].state_dict().items():
                models[f'{name}/{k}'] = v.detach().numpy().copy()
            models[f'{name}/_velocity_mean'] = np.asarray(fitted['ym'], np.float64)
            models[f'{name}/_velocity_std'] = np.asarray(fitted['ys'], np.float64)
            models[f'{name}/_rate'] = np.asarray(fitted['rate'], np.float64)
        rows.append(row)
    np.savez_compressed(RESULTS/f'{a.tag}.preds.npz', **arrays)
    if models:
        np.savez_compressed(RESULTS/f'{a.tag}.models.npz', **models)
    res = dict(tag=a.tag, protocol=a.protocol, seed=a.seed,
               member=dict(d=a.d, levels=a.levels, heads=a.heads, max_lag_bins=a.max_lag, k_winner_fraction=a.k_frac, dropout=a.dropout,
                           lr=a.lr, weight_decay=a.weight_decay, epochs=a.epochs, batch=a.batch, window_bins=a.window,
                           taus_ms=list(M.TAUS_MS)),
               sessions=rows, machine=dict(platform=platform.platform(), torch=torch.__version__, threads=torch.get_num_threads(),
                                            cpus=sorted(os.sched_getaffinity(0))),
               wall_s=round(time.time() - t0, 1), peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (RESULTS/f'{a.tag}.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(json.dumps(dict(tag=a.tag, wall_s=res['wall_s'])))


def stage_score(a):
    """Per session, the three decoders' predicted velocities are averaged; NeuroBench's R2 of the average on the full test block,
    then the six-session mean."""
    parts = a.parts.split(',')
    preds = [np.load(RESULTS/f'{t}.preds.npz') for t in parts]
    rows = []
    for name in M.SESSIONS:
        S = M.load_full(name)
        t0b, t1b = S['test']
        lab = S['Y'][t0b:t1b]
        P = [z[f'{name}__test_pred'] for z in preds]
        ens = np.mean(P, 0)
        rows.append(dict(session=name, test_bins=t1b - t0b, members=[M.r2_np(p, lab)[0] for p in P],
                         ensemble=M.r2_np(ens, lab)[0], ensemble_official=M.r2_official(ens, lab)))
    res = dict(parts=parts, sessions=rows, six_session=float(np.mean([r['ensemble'] for r in rows])),
               six_session_official=float(np.mean([r['ensemble_official'] for r in rows])),
               member_mean=float(np.mean([np.mean(r['members']) for r in rows])))
    (RESULTS/f'{a.tag}.score.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(dict(six_session=round(res['six_session'], 4), member_mean=round(res['member_mean'], 4))))


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=('fetch', 'fit', 'score'))
    ap.add_argument('--tag', default='')
    ap.add_argument('--protocol', choices=('official', 'dev'), default='official')
    ap.add_argument('--sessions', default=','.join(M.SESSIONS))
    ap.add_argument('--parts', default='')
    ap.add_argument('--arm', default='T', choices=('T',))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--d', type=int, default=96)
    ap.add_argument('--levels', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--max-lag', type=int, default=64)
    ap.add_argument('--k-frac', type=float, default=0.25)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--weight-decay', type=float, default=5e-2)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--evals', type=int, default=8)
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)
    if a.stage != 'fetch' and (not a.tag or Path(a.tag).name != a.tag):
        raise SystemExit('--tag NAME is required (a bare name)')
    dict(fetch=stage_fetch, fit=stage_fit, score=stage_score)[a.stage](a)


if __name__ == '__main__':
    main()
