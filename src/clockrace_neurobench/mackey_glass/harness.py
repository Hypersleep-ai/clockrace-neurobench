"""Mackey-Glass through NeuroBench's own Benchmark: footprint, connection sparsity, SMAPE, activation sparsity and synaptic
operations of a saved model, per repeat, as the official example examples/mackey_glass/lstm_benchmark.py runs them.

    python -m clockrace_neurobench.mackey_glass.harness --from mg17 --tau 17 --repeats 0-29

The harness feeds the repeat's 750 test samples as one batch. The model reads only the first one, x[750]; the warm pass over
x[0..750] runs on a copy of each forecaster that the harness does not see (as the official LSTM warms on the training inputs
before Benchmark.run), and the 749 autonomous steps of every stream run on the forecasters held as submodules, whose Linear layers
and k-winner activations the harness hooks. The harness counts operations only in Linear, Conv and RNN layers: the race scores
and value delivery, the k-winner selection and the stream noise are outside its count (member.member_work counts them). The forecast is the mean over the streams of all forecasters, exactly as member.forecast_streams
and member.combine compute it.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import member as M
from .run import RESULTS


class KWinner(nn.Module):
    """The refiner's activation as a module, so the harness counts its zeros: ReLU, then only the top k units fire."""

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, z):
        u = torch.relu(z)
        if self.k < u.shape[-1]:
            u = u*(u >= u.topk(self.k, dim=-1).values[..., -1:])
        return u


class EvalLevel(nn.Module):
    """A trained race level's step, with the same arithmetic and its refiner activation as a KWinner module."""

    def __init__(self, level, heads, L):
        super().__init__()
        self.heads, self.L = heads, L
        self.n1, self.n2, self.qkv, self.out, self.clock = level.n1, level.n2, level.qkv, level.out, level.clock
        self.up, self.down, self.drop = level.up, level.down, level.drop
        self.kwin = KWinner(level.k)

    def step(self, h, cache):
        B, _, D = h.shape
        dh = D//self.heads
        q, k, v = self.qkv(self.n1(h)).view(B, 1, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
        kc = k if cache is None else torch.cat([cache[0], k], 2)
        vc = v if cache is None else torch.cat([cache[1], v], 2)
        n = kc.shape[2]
        lag = torch.arange(n - 1, -1, -1)
        sc = torch.matmul(q, kc.transpose(-1, -2))/math.sqrt(dh) + self.clock[:, lag][None, :, None, :]
        a = torch.matmul(torch.softmax(sc, -1), vc)
        h = h + self.drop(self.out(a.transpose(1, 2).reshape(B, 1, D)))
        return h + self.drop(self.down(self.kwin(self.up(self.n2(h))))), (kc[:, :, -self.L:], vc[:, :, -self.L:])


class EvalForecaster(nn.Module):
    """A trained forecaster's step with EvalLevels; the front-end update is the forecaster's own."""

    def __init__(self, net, heads):
        super().__init__()
        self.enc, self.norm, self.head = net.enc, net.norm, net.head
        self.levels = nn.ModuleList([EvalLevel(lv, heads, net.L) for lv in net.levels])
        self.register_buffer('lam', net.lam)
        self._net = [net]

    def step(self, f, caches):
        h = self.enc(f)
        new = []
        for lv, c in zip(self.levels, caches):
            h, c2 = lv.step(h, c)
            new.append(c2)
        return self.head(self.norm(h))[:, 0, 0], new


class EnsembleForecaster(nn.Module):
    """The forecasters of one repeat as one model: forward(batch of test samples) -> [n, 1] forecasts in data units."""

    def __init__(self, nets, scales, seeds, c, streams, sigma, train_inputs, tau, repeat):
        super().__init__()
        self.members = nn.ModuleList([EvalForecaster(n, c['heads']) for n in nets])
        self._warm = [copy.deepcopy(n) for n in nets]
        self.scales, self.seeds, self.streams, self.sigma = scales, seeds, streams, sigma
        self.train_inputs, self.tau, self.repeat = np.asarray(train_inputs, np.float64), tau, repeat

    def member_streams(self, i, u_warm, n_pred):
        warm_net, ev = self._warm[i], self.members[i]
        sdelta, mu, sd = self.scales[i]
        K, S = warm_net.taps, self.streams
        g = torch.Generator().manual_seed(int(self.seeds[i]*100003 + self.repeat*101 + self.tau))
        with torch.no_grad():
            f = torch.from_numpy(M.features_np(u_warm[None], K, warm_net.taus))
            out, caches = warm_net(f, return_cache=True)
            cs = [(k[:, :, -warm_net.L:].expand(S, -1, -1, -1).contiguous(), v[:, :, -warm_net.L:].expand(S, -1, -1, -1).contiguous())
                  for k, v in caches]
            tp, tr = f[:, -1, :K].expand(S, -1).contiguous(), f[:, -1, K:].expand(S, -1).contiguous()
            pred = (float(u_warm[-1]) + sdelta*out[:, -1]).expand(S).contiguous()
            preds = [pred.clone()]
            for _ in range(n_pred - 1):
                fed = pred if self.sigma == 0 else pred + self.sigma*torch.randn(S, generator=g)
                tp, tr, fn = warm_net.feed(tp, tr, fed)
                o, cs = ev.step(fn, cs)
                pred = fed + sdelta*o
                preds.append(pred.clone())
        return torch.stack(preds, 1).double().numpy()*sd + mu

    def forward(self, batch):
        x750 = float(batch[0].reshape(-1)[0])
        raw = np.concatenate([self.train_inputs, [x750]])
        P = []
        for i in range(len(self.members)):
            sdelta, mu, sd = self.scales[i]
            P.append(self.member_streams(i, (raw - mu)/sd, batch.shape[0]))
        return torch.from_numpy(M.combine(np.concatenate(P, 0), 'mean')).reshape(-1, 1)


def load_models(src):
    rec = json.loads((RESULTS/f'{src}.json').read_text())
    z = np.load(RESULTS/f'{src}.models.npz')
    states = {}
    for key in z.files:
        w, name = key.split('/', 1)
        states.setdefault(w, {})[name] = z[key]
    return rec, states


def benchmark_repeat(rec, states, tau, repeat, mode):
    """One repeat through Benchmark.run with the official example's metric list; returns its results and the forecasts."""
    from torch.utils.data import DataLoader, Subset
    from neurobench.benchmarks import Benchmark
    from neurobench.datasets import MackeyGlass
    from neurobench.metrics.static import ConnectionSparsity, Footprint
    from neurobench.metrics.workload import SMAPE, ActivationSparsity, SynapticOperations
    from neurobench.models import TorchModel
    torch.set_num_threads(1)
    c = rec['member_config']
    S, X = next((s, x) for m, s, x in M.parse_modes(rec['modes']) if m == mode)
    nets, scales = [], []
    for s in rec['seeds']:
        st = dict(states[f't{tau}_r{repeat}_s{s}'])
        sc = st.pop('_scale')
        nets.append(M.net_from_state(c, st))
        scales.append((float(sc[0]), float(sc[1]), float(sc[2])))
    offset = float((torch.arange(0., 0.5*M.REPEATS, 0.5)*M.LYAP_PTS)[repeat].item())
    mg = MackeyGlass(str(M.DATA/f'mg_{tau}.npy'), start_offset=offset, bin_window=1, download=False)
    train_x = mg[mg.ind_train][0].reshape(-1).double().numpy()
    raw = M.official_slice(tau, repeat, rec['mode'])
    assert np.array_equal(train_x, raw[:M.TRAIN]), 'the harness training inputs equal the official slice'
    model = EnsembleForecaster(nets, scales, rec['seeds'], c, S, X, train_x, tau, repeat)
    tm = TorchModel(model)
    tm.add_activation_module(KWinner)
    loader = DataLoader(Subset(mg, mg.ind_test), batch_size=mg.testtime_pts, shuffle=False)
    bench = Benchmark(tm, loader, [], [], [[Footprint, ConnectionSparsity], [SMAPE, ActivationSparsity, SynapticOperations]])
    res = bench.run(quiet=True)
    with torch.no_grad():
        forecast = model(next(iter(loader))[0]).reshape(-1).numpy()
    return res, forecast


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='src', required=True)
    ap.add_argument('--tau', type=int, default=17)
    ap.add_argument('--repeats', default='0-29')
    ap.add_argument('--mode', default='s16n0.003')
    a = ap.parse_args(argv)
    rec, states = load_models(a.src)
    rows = []
    for r in M.parse_list(a.repeats):
        res, _ = benchmark_repeat(rec, states, a.tau, r, a.mode)
        rows.append(dict(repeat=r, **{k: (v if not isinstance(v, dict) else dict(v)) for k, v in res.items()}))
        print(json.dumps(rows[-1]), flush=True)
    keys = ('SMAPE', 'ConnectionSparsity', 'ActivationSparsity')
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    mean.update({f'SynapticOperations.{k}': float(np.mean([r['SynapticOperations'][k] for r in rows]))
                 for k in rows[0]['SynapticOperations']})
    mean['Footprint'] = rows[-1]['Footprint']
    out = dict(source=a.src, tau=a.tau, mode=a.mode, repeats=rows, mean=mean)
    (RESULTS/f'{a.src}.harness.{a.mode}.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(json.dumps(mean))


if __name__ == '__main__':
    main()
