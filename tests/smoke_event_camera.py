"""Smoke test of the event-camera entry: the command line builds; synthetic moving-edge events pass the race front end, a
placement copy and the mirrors; the spatial readout and the temporal member fit one pass on a handful of clips."""
import argparse
import importlib

import numpy as np


def synthetic_events(rng, n=4000, w=346, h=260):
    t = np.sort(rng.integers(0, 600_000, n))
    x = np.clip((40 + t/3000 + rng.normal(0, 2, n)).astype(int), 0, w - 1)
    y = np.clip(rng.integers(60, 200, n), 0, h - 1)
    p = rng.integers(0, 2, n)
    return x.astype(np.int16), y.astype(np.int16), p.astype(np.int8), t.astype(np.int64)


def smoke(tmp):
    import torch
    C = importlib.import_module('clockrace_neurobench.event_camera.chl')
    R = importlib.import_module('clockrace_neurobench.event_camera.run')
    R.get_parser().parse_args(['--stage', 'fit', '--member', 'T', '--seed', '6'])
    rng = np.random.default_rng(0)
    fr = C.frame(C.W, C.H, R.CFG)
    a = R.fit_args()
    X, M, y = [], [], []
    for i in range(6):
        x, yy, p, t = synthetic_events(rng)
        cp = C.copy_events(x, yy, p, t, np.random.default_rng([1, i]), a)
        for xs, ys, ps, ts in ((x, yy, p, t), cp[:4]):
            ev, work = C.race_events(xs, ys, ps, ts, R.CFG, fr)
            f, _, _ = C.bag_state(ev, xs, ys, work['events'], R.CFG, fr)
            X.append(f.astype(np.float32))
            M.append(C.window_maps(ev, R.CFG, a.map_ms, fr))
            y.append(i % 3)
    X, y = np.stack(X), np.array(y)
    perm = C.state_mirror_permutation(fr)
    assert sorted(perm.tolist()) == list(range(X.shape[1]))
    dev = torch.device('cpu')
    (p,), params = C.fit_spatial(np.concatenate([X, X[:, perm]]), np.concatenate([y, y]), [X], fr, R.CFG, 8, 0, 0.1, 1, dev)
    assert p.shape == (len(X), C.CLASSES) and np.isfinite(p).all()
    store = C.MapStore.from_list(M, np.array([4000]*len(M)), y, dev, 1.0)
    ta = R.fit_args(**dict(R.T_SET, epochs=1, d=16, levels=1, enc=8, batch=4))
    items = [(0, i, mir) for i in range(len(M)) for mir in (0, 1)]
    ((law, _),), info = C.train_temporal(fr, (store,), items, [(store, np.arange(len(M)))], ta, lambda r: None)
    assert law.shape == (len(M), C.CLASSES) and np.allclose(law.sum(1), 1)
    return 'front end, copy, mirror and both readouts'
