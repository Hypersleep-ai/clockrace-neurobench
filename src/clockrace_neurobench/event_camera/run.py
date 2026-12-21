"""THU-EACT-50-CHL: the reported result, end to end.

    python -m clockrace_neurobench.event_camera.run --stage verify            (the extracted dataset against its SHA-256 list)
    python -m clockrace_neurobench.event_camera.run --stage cache --shard 0/4 --procs 4     (and shards 1/4, 2/4, 3/4)
    python -m clockrace_neurobench.event_camera.run --stage test-cache --procs 4
    python -m clockrace_neurobench.event_camera.run --stage fit --member S --seed 6        (S and T, seeds 6 to 14)
    python -m clockrace_neurobench.event_camera.run --stage read
    python -m clockrace_neurobench.event_camera.run --stage cv-fold --member T --fold 0 --seed 6  (selection protocol)

The cache stage computes the counter states and per-window race maps of the 1,786 training clips and of six placement copies of
each (CPU). Each fit trains one spatial readout (S) or one temporal member (T) on all 14 training subjects, their copies and the
mirrors of all, with deterministic GPU kernels, and saves the class probabilities of the 544 test clips. The read averages S and T
within each seed triplet (6-8, 9-11, 12-14), averages the two, and reports the mean over the triplets of the triplet's top-1
accuracy. The selection protocol held out two training subjects per fold (seven folds); cv-fold fits one fold.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from . import chl as C

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
CFG = dict(C.FRONT_END, fast_us=6300)
TEST_SEED_OFFSET = 7
TRIPLETS = ((6, 7, 8), (9, 10, 11), (12, 13, 14))
RESULTS = Path(os.environ.get('CHL_RESULTS', C.ROOT/'results/event_camera'))
FILES_SHA256 = Path(__file__).resolve().parents[3]/'entries/event_camera/chl_files.sha256'

def fit_args(**kw):
    """The settings of the reported result: copies, map windows, the spatial readout and the temporal member."""
    a = argparse.Namespace(aug=6, shift_x=50, shift_y=44, scale=1.27, crop=0.8, aug_seed=1, map_ms=100, hidden=64, weight_decay=None,
                           epochs=None, d=96, levels=4, heads=4, enc=32, max_lag=64, k_frac=0.25, dropout=0.1, lr=2e-3, batch=64,
                           device_store_gib=1.5, cpu=False, prefetch=True, taus=[0.25, 0.5, 1.0, 2.0], folds=None, seeds='6', seed=6,
                           gpu_cap_gib=8.0, tag=None)
    for k, v in kw.items():
        setattr(a, k, v)
    return a

S_SET = dict(hidden=64, weight_decay=1e-1, epochs=100)

T_SET = dict(weight_decay=5e-2, epochs=30)

def deterministic():
    """Bit-repeatable GPU fits: PyTorch's deterministic algorithms; exact attention in the math backend; adaptive
    average pooling whose forward is torch's own and whose gradient is the same sum written as a product with the fixed pooling
    matrix (the CUDA backward of the pooling adds with atomics)."""
    import torch
    orig = torch.nn.functional.adaptive_avg_pool2d
    mats = {}

    def matrix(h, w, oh, ow, device, dtype):
        key = (h, w, oh, ow, device, dtype)
        if key not in mats:
            M = torch.zeros(oh*ow, h*w, dtype=torch.float64)
            for i in range(oh):
                r0, r1 = (i*h)//oh, math.ceil((i + 1)*h/oh)
                for j in range(ow):
                    c0, c1 = (j*w)//ow, math.ceil((j + 1)*w/ow)
                    for r in range(r0, r1):
                        M[i*ow + j, r*w + c0:r*w + c1] = 1.0/((r1 - r0)*(c1 - c0))
            mats[key] = M.to(device=device, dtype=dtype)
        return mats[key]

    class Pool(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, size):
            ctx.shape, ctx.size = x.shape, size
            return orig(x, size)

        @staticmethod
        def backward(ctx, g):
            n, c, h, w = ctx.shape; oh, ow = ctx.size
            return (g.reshape(n*c, oh*ow) @ matrix(h, w, oh, ow, g.device, g.dtype)).reshape(n, c, h, w), None

    def pool(x, output_size):
        return Pool.apply(x, (output_size, output_size) if isinstance(output_size, int) else tuple(output_size))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_flash_sdp(False)
    if hasattr(torch.backends.cuda, 'enable_cudnn_sdp'):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.nn.functional.adaptive_avg_pool2d = pool

def spatial_fit(fr, tr, au, fit_tr, fit_au, eval_sets, seed, dev):
    """The spatial readout fitted on the chosen training rows (originals, copies) and their mirrors; class probabilities of eval_sets."""
    X, y, XA, yA = tr['X'], tr['y'], au['X'], au['y']
    perm = C.state_mirror_permutation(fr)
    Xf = np.concatenate([X[fit_tr], XA[fit_au]]); yf = np.concatenate([y[fit_tr], yA[fit_au]])
    Xf = np.concatenate([Xf, Xf[:, perm]]); yf = np.concatenate([yf, C.MIRROR_LABEL[yf]])
    return C.fit_spatial(Xf, yf, eval_sets, fr, CFG, S_SET['hidden'], seed, S_SET['weight_decay'], S_SET['epochs'], dev)

def temporal_fit(fr, O, A, fit_tr, fit_au, eval_pairs, a, seed_offset, log):
    """The temporal member fitted on the chosen originals and copies with their mirrors; clip laws of eval_pairs."""
    import torch
    torch.manual_seed(a.seed*100 + seed_offset)
    items = [(0, int(i), mir) for i in np.flatnonzero(fit_tr) for mir in (0, 1)] + [(1, int(i), mir) for i in np.flatnonzero(fit_au) for mir in (0, 1)]
    return C.train_temporal(fr, (O, A), items, eval_pairs, a, log)

def stores(a, dev):
    tr = C.load_cache(CFG, a, 'train', True, with_x=False); au = C.load_cache(CFG, a, 'aug', True, with_x=False)
    O = C.MapStore(tr.pop('flat'), tr['off'], tr['windows'], tr['events'], tr['y'], dev, a.device_store_gib)
    A = C.MapStore(au.pop('flat'), au['off'], au['windows'], au['events'], au['y'], dev, a.device_store_gib)
    return tr, au, O, A

def test_rows():
    rows = []
    for line in (C.DATA/'test.txt').read_text().split('\n'):
        if not line.strip():
            continue
        f, lab = line.split(); name = f.split('/')[-1]
        p = int(name.split('P')[1].split('C')[0])
        rows.append((name, int(lab), p))
    return rows

def test_cache_path():
    return C.CACHE/'test_v1_r2_w50000_f6300_c16_g32_t30_m8_p100.npz'

def load_test_cache(with_maps):
    z = np.load(test_cache_path())
    d = dict(X=z['X'], windows=z['windows'], events=z['events'], names=z['names'], subjects=z['subjects'])
    if with_maps:
        assert int(z['maps'].max(initial=0)) < 32768
        d['flat'] = z['maps'].astype(np.int16); d['off'] = np.concatenate([[0], np.cumsum(d['windows'])[:-1]])
    return d

def file_hashes():
    out = {}
    for line in FILES_SHA256.read_text().splitlines():
        digest, name = line.split(None, 1)
        out[name.strip()] = digest
    return out


def stage_verify(a):
    hashes = file_hashes()
    bad = [n for n, d in hashes.items() if C.sha_file(C.DATA/n) != d]
    if bad:
        raise SystemExit(f'{len(bad)} files differ from the SHA-256 list, e.g. {bad[:3]}')
    print(json.dumps(dict(verified=len(hashes), data=str(C.DATA))))


def stage_cache(a):
    k, n = (int(v) for v in a.shard.split('/'))
    C.build_shard(CFG, fit_args(procs=a.procs), (k, n))


def stage_test_cache(a):
    if test_cache_path().exists():
        raise SystemExit(f'{test_cache_path()} exists')
    started = time.time()
    hashes = file_hashes() if FILES_SHA256.exists() else {}
    rows = test_rows()
    for name in ['test.txt'] + [r[0] for r in rows]:
        if hashes and C.sha_file(C.DATA/name) != hashes[name]:
            raise SystemExit(f'{name} differs from the SHA-256 list')
    a0 = fit_args(aug=0)
    tr = C.load_cache(CFG, fit_args(), 'train', True)
    trl = C.train_list()
    for i in (0, 700, 1500):
        if i < len(trl):
            _, _, _, res = C.clip_outputs((i, trl[i][0], -1, trl[i][2], CFG, a0))
            assert np.array_equal(res[0]['X'], tr['X'][i]) and np.array_equal(res[0]['maps'], tr['flat'][tr['off'][i]:tr['off'][i] + tr['windows'][i]])
    del tr
    jobs = [(i, name, -1, p, CFG, a0) for i, (name, _, p) in enumerate(rows)]
    with mp.get_context('fork').Pool(a.procs) as pool:
        res = sorted(pool.imap_unordered(C.clip_outputs, jobs, chunksize=4), key=lambda r: r[0])
    X = np.stack([r[3][0]['X'] for r in res])
    maps = [r[3][0]['maps'] for r in res]
    work = {k_: int(sum(r[3][0]['work'][k_] for r in res)) for k_ in res[0][3][0]['work']}
    tmp = test_cache_path().with_suffix('.tmp.npz')
    np.savez_compressed(tmp, X=X, maps=np.concatenate(maps), windows=np.array([len(m) for m in maps]),
                        events=np.array([r[3][0]['events'] for r in res]), names=np.array([n for n, _, _ in rows]),
                        subjects=np.array([p for _, _, p in rows]), work=json.dumps(work))
    os.replace(tmp, test_cache_path())
    print(json.dumps(dict(clips=len(rows), work_per_clip={k_: v/len(rows) for k_, v in work.items()},
                          wall_s=round(time.time() - started))), flush=True)


def stage_fit(a):
    deterministic()
    started = time.time()
    fr = C.frame(C.W, C.H, CFG)
    s = int(a.seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS/f'{a.member}_seed{s}'
    if out.with_suffix('.npy').exists():
        raise SystemExit(f'{out}.npy exists')
    if a.member == 'S':
        sa = fit_args(gpu_cap_gib=5.0, **S_SET)
        dev = C.device(sa)
        tr = C.load_cache(CFG, sa, 'train', False)
        au = C.load_cache(CFG, sa, 'aug', False)
        te = load_test_cache(False)
        (p,), params = spatial_fit(fr, tr, au, np.ones(len(tr['y']), bool), np.ones(len(au['y']), bool), [te['X']], s, dev)
        info = dict(parameters=params)
    else:
        ta = fit_args(seed=s, gpu_cap_gib=8.0, **T_SET)
        dev = C.device(ta)
        tr, au, O, A = stores(ta, dev)
        te = load_test_cache(True)
        Tst = C.MapStore(te.pop('flat'), te['off'], te['windows'], te['events'], np.zeros(len(te['windows']), dtype=np.int64), dev,
                         ta.device_store_gib)
        log = lambda r: print(json.dumps(dict(r, member='T')), flush=True)
        ta.seed = s
        ((p, _),), inf = temporal_fit(fr, O, A, np.ones(len(tr['y']), bool), np.ones(len(au['y']), bool),
                                      [(Tst, np.arange(len(te['windows'])))], ta, TEST_SEED_OFFSET, log)
        info = dict(parameters=inf['parameters'], steps=inf['steps'], s_per_step=inf['s_per_step'])
    np.save(out.with_suffix('.npy'), p)
    out.with_suffix('.json').write_text(json.dumps(dict(member=a.member, seed=s, wall_s=round(time.time() - started, 1),
                                                        sha256=C.sha_file(out.with_suffix('.npy')), **info), indent=1) + '\n')
    print(json.dumps(dict(member=a.member, seed=s, **info)), flush=True)


def triplet_laws():
    laws = {}
    for member in ('S', 'T'):
        for t in TRIPLETS:
            laws[(member, t)] = np.mean([np.load(RESULTS/f'{member}_seed{sd}.npy') for sd in t], 0)
    return laws


def stage_read(a):
    rows = test_rows()
    y = np.array([r[1] for r in rows])
    te = np.load(test_cache_path())
    assert list(te['names']) == [r[0] for r in rows]
    laws = triplet_laws()
    trip = {}
    for t in TRIPLETS:
        law = (laws[('S', t)] + laws[('T', t)])/2
        trip['-'.join(map(str, t))] = dict(ST=float((law.argmax(1) == y).mean()), S=float((laws[('S', t)].argmax(1) == y).mean()),
                                           T=float((laws[('T', t)].argmax(1) == y).mean()))
    res = dict(clips=int(len(y)), accuracy=float(np.mean([v['ST'] for v in trip.values()])), triplets=trip,
               spatial_readouts=float(np.mean([v['S'] for v in trip.values()])),
               temporal_members=float(np.mean([v['T'] for v in trip.values()])))
    (RESULTS/'read.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res), flush=True)


def stage_cv_fold(a):
    if a.deterministic:
        deterministic()
    fr = C.frame(C.W, C.H, CFG)
    k, s = a.fold, a.seed
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.member == 'S':
        sa = fit_args(seeds=str(s), gpu_cap_gib=5.0, **S_SET)
        dev = C.device(sa)
        tr = C.load_cache(CFG, sa, 'train', False)
        au = C.load_cache(CFG, sa, 'aug', False)
        fold = C.subject_folds(tr['subjects'])
        foldA = C.subject_folds(np.concatenate([tr['subjects'], au['subjects']]))[len(tr['subjects']):]
        ev = fold == k
        (p,), _ = spatial_fit(fr, tr, au, fold != k, foldA != k, [tr['X'][ev]], s, dev)
    else:
        ta = fit_args(seed=s, folds=str(k), gpu_cap_gib=8.0, **T_SET)
        dev = C.device(ta)
        tr, au, O, A = stores(ta, dev)
        fold = C.subject_folds(tr['subjects'])
        foldA = C.subject_folds(np.concatenate([tr['subjects'], au['subjects']]))[len(tr['subjects']):]
        ((p, _),), _ = temporal_fit(fr, O, A, fold != k, foldA != k, [(O, np.flatnonzero(fold == k))], ta, k, lambda r: None)
    name = RESULTS/(f'cv_{a.member}_fold{k}_seed{s}' + ('' if a.deterministic else '_nondet'))
    np.save(f'{name}.npy', p)
    y = tr['y'][fold == k]
    print(json.dumps(dict(member=a.member, fold=k, seed=s, clips=int(len(p)), accuracy=float((p.argmax(1) == y).mean()))), flush=True)


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', required=True, choices=('verify', 'cache', 'test-cache', 'fit', 'read', 'cv-fold'))
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--member', choices=('S', 'T'))
    ap.add_argument('--seed', type=int, default=6)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--no-deterministic', dest='deterministic', action='store_false')
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)
    dict(verify=stage_verify, cache=stage_cache, **{'test-cache': stage_test_cache}, fit=stage_fit, read=stage_read,
         **{'cv-fold': stage_cv_fold})[a.stage](a)


if __name__ == '__main__':
    main()
