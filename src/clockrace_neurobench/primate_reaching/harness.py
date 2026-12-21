"""Primate reaching through NeuroBench's own Benchmark: footprint, connection sparsity, R2, activation sparsity and synaptic
operations of three saved decoders averaged, per session, as the official example examples/primate_reaching/benchmark_2d_ann.py
runs them.

    python -m clockrace_neurobench.primate_reaching.harness --from pr_s0,pr_s1,pr_s2

The harness feeds the test block in order, in batches of 8,192 bins. The model keeps the front-end trace state and the last
levels x race-window feature rows between batches, so each batch is decoded exactly as member.predict_stream decodes that chunk:
the outputs equal the streaming evaluation of the whole block. The harness counts operations only in Linear, Conv and RNN layers;
the race scores and value delivery, the k-winner selection and the trace updates are outside its count (member.member_work counts
them), and the context rows recomputed at each batch boundary are inside it.
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import lfilter

from . import member as M
from .run import RESULTS

BATCH = 8192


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
    """A trained race level with the same arithmetic and its refiner activation as a KWinner module."""

    def __init__(self, level):
        super().__init__()
        self.heads, self.L = level.clock.shape[0], level.clock.shape[1] - 1
        self.n1, self.n2, self.qkv, self.out, self.clock = level.n1, level.n2, level.qkv, level.out, level.clock
        self.up, self.down, self.drop = level.up, level.down, level.drop
        self.kwin = KWinner(level.k)

    def forward(self, h):
        B, T, D = h.shape
        dh = D//self.heads
        q, k, v = self.qkv(self.n1(h)).view(B, T, 3, self.heads, dh).permute(2, 0, 3, 1, 4)
        h = h + self.drop(self.out(M.local_race(q, k, v, self.clock, self.L).transpose(1, 2).reshape(B, T, D)))
        return h + self.drop(self.down(self.kwin(self.up(self.n2(h)))))


class EvalDecoder(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.register_buffer('mu', net.mu)
        self.register_buffer('sd', net.sd)
        self.inp, self.enc, self.norm, self.head = net.inp, net.enc, net.norm, net.head
        self.levels = nn.ModuleList([EvalLevel(lv) for lv in net.levels])

    def forward(self, f):
        h = self.enc(self.inp((f - self.mu)/self.sd))
        for lv in self.levels:
            h = lv(h)
        return self.head(self.norm(h))


class EnsembleDecoder(nn.Module):
    """Three decoders of one session as one streaming model: forward(batch [B, 1, C] of bins) -> mean velocity [B, 2]."""

    def __init__(self, nets, scales, rate, levels, L):
        super().__init__()
        self.members = nn.ModuleList([EvalDecoder(n).eval() for n in nets])
        self.scales = scales
        self.ctx = levels*L
        self.rate = np.asarray(rate).astype(np.float32)
        self.lams = [np.float32(math.exp(-M.BIN_MS/tau)) for tau in M.TAUS_MS]
        self.reset()

    def reset(self):
        self.zi = [(lam*self.rate)[None] for lam in self.lams]
        self.prev = None

    def features(self, x):
        n, C = x.shape
        Fb = np.empty((n, C*(1 + len(M.TAUS_MS))), np.float16)
        Fb[:, :C] = x
        for j, lam in enumerate(self.lams):
            tr, self.zi[j] = lfilter(np.array([1 - lam], np.float32), np.array([1, -lam], np.float32), x, axis=0, zi=self.zi[j])
            Fb[:, C*(j + 1):C*(j + 2)] = tr
        return Fb

    def forward(self, batch):
        x = batch.reshape(batch.shape[0], -1).cpu().numpy().astype(np.float32)
        Fb = self.features(x)
        Fc = Fb if self.prev is None else np.concatenate([self.prev, Fb], 0)
        start = len(Fc) - len(Fb)
        preds = []
        with torch.no_grad():
            for m, (ym, ys) in zip(self.members, self.scales):
                o = m(torch.from_numpy(Fc.astype(np.float32))[None])[0][start:].numpy()
                preds.append((o*ys + ym).astype(np.float32))
        self.prev = Fc[-self.ctx:]
        return torch.from_numpy(np.mean(preds, 0))


def load(parts, name, d, levels, heads, max_lag, k_frac, dropout):
    """The three saved decoders of one session (fit records of `parts`)."""
    nets, scales, rate = [], [], None
    for t in parts:
        z = np.load(RESULTS/f'{t}.models.npz')
        st = {k.split('/', 1)[1]: z[k] for k in z.files if k.startswith(name + '/')}
        ym, ys, r = st.pop('_velocity_mean'), st.pop('_velocity_std'), st.pop('_rate')
        net = M.build_member(st['enc.weight'].shape[1], d, levels, heads, max_lag, k_frac, dropout, st['mu'], st['sd'])
        net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in st.items()})
        nets.append(net.eval())
        scales.append((ym, ys))
        rate = r if rate is None else rate
    return nets, scales, rate


def benchmark_session(nets, scales, rate, levels, L, name):
    from torch.utils.data import DataLoader, Subset
    from neurobench.benchmarks import Benchmark
    from neurobench.metrics.static import ConnectionSparsity, Footprint
    from neurobench.metrics.workload import R2, ActivationSparsity, SynapticOperations
    from neurobench.models import TorchModel
    ds = M.official_dataset(name)
    model = EnsembleDecoder(nets, scales, rate, levels, L)
    tm = TorchModel(model)
    tm.add_activation_module(KWinner)
    loader = DataLoader(Subset(ds, ds.ind_test), batch_size=BATCH, shuffle=False)
    bench = Benchmark(tm, loader, [], [], [[Footprint, ConnectionSparsity], [R2, ActivationSparsity, SynapticOperations]])
    return bench.run(quiet=True), model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from', dest='src', required=True, help='the three fit tags, comma-separated')
    ap.add_argument('--d', type=int, default=96)
    ap.add_argument('--levels', type=int, default=4)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--max-lag', type=int, default=64)
    ap.add_argument('--k-frac', type=float, default=0.25)
    a = ap.parse_args(argv)
    parts = a.src.split(',')
    rows = []
    for name in M.SESSIONS:
        nets, scales, rate = load(parts, name, a.d, a.levels, a.heads, a.max_lag, a.k_frac, 0.1)
        res, _ = benchmark_session(nets, scales, rate, a.levels, a.max_lag, name)
        rows.append(dict(session=name, **{k: (v if not isinstance(v, dict) else dict(v)) for k, v in res.items()}))
        print(json.dumps(rows[-1], default=float), flush=True)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ('R2', 'Footprint', 'ConnectionSparsity', 'ActivationSparsity')}
    mean.update({f'SynapticOperations.{k}': float(np.mean([r['SynapticOperations'][k] for r in rows])) for k in rows[0]['SynapticOperations']})
    (RESULTS/f'{"+".join(parts)}.harness.json').write_text(json.dumps(dict(parts=parts, sessions=rows, mean=mean), indent=1, default=float) + '\n')
    print(json.dumps(mean))


if __name__ == '__main__':
    main()
