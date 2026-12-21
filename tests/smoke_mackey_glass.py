"""Smoke test of the Mackey-Glass entry: the command line builds; one forecaster fits five steps on a synthetic series and
forecasts in two modes."""
import importlib
from pathlib import Path

import numpy as np


def smoke(tmp):
    import torch
    M = importlib.import_module('clockrace_neurobench.mackey_glass.member')
    R = importlib.import_module('clockrace_neurobench.mackey_glass.run')
    R.get_parser().parse_args(['--stage', 'fit', '--tag', 'x'])
    M.DATA = Path(tmp)
    x = np.empty(4000)
    x[:18] = 1.2
    for t in range(17, len(x) - 1):
        x[t + 1] = x[t] + 0.2*x[t - 17]/(1 + x[t - 17]**10) - 0.1*x[t]
    np.save(M.DATA/'mg_18.npy', x[1000:])
    a = R.get_parser().parse_args(['--stage', 'fit', '--tag', 'x', '--steps', '5'])
    w = M.window_task((18, 0, 0, M.member_cfg(a), 'dev', 'single,s2n0.003'))
    assert w['streams']['s2n0.003'].shape == (2, M.TEST) and np.isfinite(w['streams']['single']).all()
    assert w['params'] == 35025
    torch.manual_seed(0)
    return 'fit and forecast'
