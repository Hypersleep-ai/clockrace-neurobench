"""Smoke test of the keyword entry: the command line builds; the network trains two steps on synthetic log-mel clips with virtual
words appended, and the session readout keys a new class."""
import importlib
import types

import numpy as np


def smoke(tmp):
    import torch
    M = importlib.import_module('clockrace_neurobench.keyword_fscil.member')
    R = importlib.import_module('clockrace_neurobench.keyword_fscil.run')
    R.get_parser().parse_args(['--stage', 'fit', '--tag', 'x'])
    rng = np.random.default_rng(0)
    feats = (rng.standard_normal((300, 101, 64))*12 - 40).astype(np.float16)
    label = np.repeat(np.arange(100), 3)
    dev = torch.device('cpu')
    front = M.Front(dev)
    front.fit_stats(feats, np.arange(300))
    net = M.TemporalFSCIL(**dict(M.member_args('keyword', 100), n_out=200))
    a = types.SimpleNamespace(lr=2e-3, weight_decay=5e-2, epochs=3, batch=64, seed=0, virtual_frac=0.25, max_steps=2)
    pairs = [(i, (i + 1) % 100) for i in range(100)]
    M.train_member(a, net, front, feats, label, np.arange(300), 100, pairs, dev)
    net.eval()
    E = M.embed_set(net, front, feats, np.arange(300), dev)[0]
    ro = M.Readout(E, torch.from_numpy(label), list(range(100)))
    ro.set_class(150, ro.tf(E[:5]).mean(0))
    assert ro.scores(E[:7], list(range(100)) + [150]).shape == (7, 101)
    return 'train and key a new class'
