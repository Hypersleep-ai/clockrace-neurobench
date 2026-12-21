"""Smoke test of the primate-reaching entry: the command line builds; a small decoder fits two epochs on a synthetic session and
streams its test block."""
import importlib
import types

import numpy as np


def smoke(tmp):
    import torch
    M = importlib.import_module('clockrace_neurobench.primate_reaching.member')
    R = importlib.import_module('clockrace_neurobench.primate_reaching.run')
    a = R.get_parser().parse_args(['--stage', 'fit', '--tag', 'x', '--d', '16', '--levels', '2', '--heads', '2', '--max-lag', '8',
                                   '--epochs', '2', '--batch', '4', '--window', '64'])
    rng = np.random.default_rng(0)
    X = (rng.random((2400, 10)) < 0.05).astype(np.uint8)
    Y = rng.standard_normal((2400, 2))

    class DS:
        samples, labels = torch.from_numpy(X.T.copy()), torch.from_numpy(Y.T.copy())
        ind_train, ind_val, ind_test = np.arange(0, 1200), np.arange(1200, 1800), np.arange(1800, 2400)
        input_feature_size = 10
    M.official_dataset = lambda name: DS()
    row, preds, fitted = M.fit_test_session(a, 's', 0, lambda d: None)
    assert preds['s__test_pred'].shape == (600, 2) and np.isfinite(preds['s__test_pred']).all()
    return 'fit and stream'
