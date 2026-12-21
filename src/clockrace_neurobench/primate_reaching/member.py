"""Primate reaching (NeuroBench non-human-primate motor prediction): the race-level decoder, its training and its streaming
evaluation.

Protocol (NeuroBench, leaderboard settings): the official PrimateReaching loader with num_steps 1, train_ratio 0.5, 4 ms bins,
no biological delay; per session the first 50% of the reaches are ind_train, the next 25% ind_val, the last 25% ind_test, each one
contiguous block in time. Input per bin: one binary value per channel; target: the fingertip velocity at the same bin; score: R2
averaged over x and y, then over the six sessions. Each block is decoded as one causal stream from a fresh state.
"""
import math
import os
import time
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get('PRIMATE_DATA', Path(__file__).resolve().parents[3]/'data/primate_reaching'))

SESSIONS = ('indy_20160622_01', 'indy_20160630_01', 'indy_20170131_02',
            'loco_20170210_03', 'loco_20170215_02', 'loco_20170301_05')

BIN_MS = 4.0

TAUS_MS = (16.0, 64.0, 256.0)

BURN_IN = 250

def official_dataset(name):
    from neurobench.datasets import PrimateReaching
    return PrimateReaching(file_path=str(DATA), filename=name, num_steps=1, train_ratio=0.5, bin_width=0.004,
                           biological_delay=0, remove_segments_inactive=False, download=False)

def load_session(name):
    """The official arrays cut at the end of the validation block: X [T, C] uint8 binary, Y [T, 2] float64
    velocity, and the block ranges."""
    ds = official_dataset(name)
    X = ds.samples.T.contiguous().numpy(); Y = ds.labels.T.contiguous().numpy()
    tr, va, te = (np.asarray(i, dtype=np.int64) for i in (ds.ind_train, ds.ind_val, ds.ind_test))
    assert X.shape[0] == Y.shape[0] and Y.shape[1] == 2 and X.shape[1] == ds.input_feature_size
    for ix in (tr, va, te):
        assert len(ix) > 0 and np.all(np.diff(ix) == 1), 'official split blocks are contiguous'
    assert tr[0] == 0 and tr[-1] + 1 == va[0] and va[-1] + 1 == te[0], 'train, val, test follow each other'
    assert bool(((X == 0) | (X == 1)).all()), 'binary channels per bin'
    end = int(va[-1]) + 1
    out = dict(X=X[:end].astype(np.uint8), Y=Y[:end].astype(np.float64), train=(0, int(tr[-1]) + 1), val=(int(va[0]), end),
               channels=int(X.shape[1]), test_bins_withheld=int(len(te)))
    del ds, X, Y
    return out

def front_end(X, start, end, rate, arm):
    """Causal features of bins [start, end) as one fresh stream: the bin's binary value and exponential traces of it at
    TAUS_MS, each trace starting at the channel's training mean rate; float16 [n, C * (1 + len(TAUS_MS))]."""
    from scipy.signal import lfilter
    x = X[start:end].astype(np.float32)
    n, C = x.shape
    rate = rate.astype(np.float32)
    gain = None
    F = np.empty((n, C*(1 + len(TAUS_MS))), np.float16)
    F[:, :C] = x
    for j, tau in enumerate(TAUS_MS):
        lam = np.float32(math.exp(-BIN_MS/tau))
        tr = lfilter(np.array([1 - lam], np.float32), np.array([1, -lam], np.float32), x, axis=0, zi=(lam*rate)[None])[0]
        F[:, C*(j + 1):C*(j + 2)] = tr
    return F, gain

def r2_np(pred, label):
    """NeuroBench's R2 definition in float64: the mean over x and y of 1 - SSE / (N var)."""
    pred, label = np.asarray(pred, np.float64), np.asarray(label, np.float64)
    out = [1 - np.sum((label[:, d] - pred[:, d])**2)/(np.var(label[:, d])*len(label)) for d in range(2)]
    return float(np.mean(out)), [float(v) for v in out]

def r2_official(pred, label):
    """NeuroBench's R2 class fed the whole stream as one batch (float32 tensors, as the harness feeds them)."""
    import torch
    from neurobench.metrics.workload import R2
    m = R2()
    m.reset()
    return float(m(None, torch.as_tensor(np.asarray(pred, np.float32)), (None, torch.as_tensor(np.asarray(label, np.float32)))))

def local_race(q, k, v, clock, L):
    """Bin t races its candidates t-L..t (lags 0..L) at rate exp(q.k / sqrt(dh) + clock[head, lag]): the normalized
    rates weight the delivered values. Computed in blocks of L bins, each block against itself and the previous block; candidates
    before the stream start do not exist."""
    import torch
    F = torch.nn.functional
    B, H, T, dh = q.shape
    pad = (-T) % L
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    nb = (T + pad)//L
    qb, kb, vb = (t.reshape(B, H, nb, L, dh) for t in (q, k, v))
    kc = torch.cat([F.pad(kb, (0, 0, 0, 0, 1, 0))[:, :, :nb], kb], 3)
    vc = torch.cat([F.pad(vb, (0, 0, 0, 0, 1, 0))[:, :, :nb], vb], 3)
    s = torch.matmul(qb, kc.transpose(-1, -2))/math.sqrt(dh)
    i = torch.arange(L, device=q.device)[:, None]; j = torch.arange(2*L, device=q.device)[None, :]
    lag = L + i - j
    bias = clock[:, lag.clamp(0, L)].masked_fill((lag < 0) | (lag > L), float('-inf'))
    first = torch.zeros(nb, 1, 2*L, dtype=torch.bool, device=q.device); first[0, :, :L] = True
    s = (s + bias[None, :, None]).masked_fill(first[None, None], float('-inf'))
    out = torch.matmul(torch.softmax(s, -1), vc)
    return out.reshape(B, H, nb*L, dh)[:, :, :T]

def build_member(n_feat, d, levels, heads, L, k_frac, dropout, mu, sd):
    import torch
    nn = torch.nn

    class RaceLevel(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.qkv, s.out = nn.Linear(d, 3*d), nn.Linear(d, d)
            s.clock = nn.Parameter(torch.zeros(heads, L + 1))
            s.up, s.down = nn.Linear(d, 2*d), nn.Linear(2*d, d)
            s.k = max(1, int(round(2*d*k_frac))); s.drop = nn.Dropout(dropout)

        def forward(s, h):
            B, T, D = h.shape; dh = D//heads
            q, k, v = s.qkv(s.n1(h)).view(B, T, 3, heads, dh).permute(2, 0, 3, 1, 4)
            h = h + s.drop(s.out(local_race(q, k, v, s.clock, L).transpose(1, 2).reshape(B, T, D)))
            u = torch.relu(s.up(s.n2(h)))
            if s.k < u.shape[-1]:
                u = u*(u >= u.topk(s.k, dim=-1).values[..., -1:])
            return h + s.drop(s.down(u))

    class Member(nn.Module):
        def __init__(s):
            super().__init__()
            s.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32))
            s.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))
            s.inp = nn.Dropout(dropout)
            s.enc = nn.Linear(n_feat, d)
            s.levels = nn.ModuleList([RaceLevel() for _ in range(levels)])
            s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, 2)

        def forward(s, f):
            h = s.enc(s.inp((f - s.mu)/s.sd))
            for lv in s.levels:
                h = lv(h)
            return s.head(s.norm(h))
    return Member()

def predict_stream(net, F, levels, L, chunk=8192):
    """Exact streaming outputs over a whole block: each chunk of bins is computed with levels * L bins of earlier
    context, which is the whole receptive field."""
    import torch
    ctx = levels*L; out = np.empty((len(F), 2), np.float32)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(F), chunk):
            a = max(0, s - ctx); e = min(len(F), s + chunk)
            o = net(torch.from_numpy(F[a:e].astype(np.float32))[None])[0]
            out[s:e] = o[s - a:].numpy()
    return out

def member_work(C, d, levels, heads, L, k_frac, active, fired, arm):
    """Work per bin of one decoder at steady state. active = mean channels that fired in the bin; fired = channels with
    a non-zero trace. NeuroBench's definition counts the products of non-zero inputs with non-zero weights in Linear, Conv and RNN
    layers, biases excluded; the race arithmetic (q.k scores and value delivery) is not a NeuroBench layer and is reported
    separately."""
    K = len(TAUS_MS); k = max(1, int(round(2*d*k_frac))); n = L + 1
    enc = (active + K*fired)*d
    lin = levels*(3*d*d + d*d + 2*d*d + k*d) + 2*d
    race = levels*(2*n*d + 3*n*heads)
    front = K*C
    norm = levels*2*5*d + 5*d
    select = levels*2*d
    return dict(neurobench_effective_macs=float(enc + lin), race_macs=float(race), front_end_ops=float(front),
                norm_and_select_ops=float(norm + select), total_ops=float(enc + lin + race + front + norm + select))

def fit_session(a, name, si, report):
    import torch
    t0 = time.time()
    S = load_session(name); X, Y, C = S['X'], S['Y'], S['channels']
    tr0, tr1 = S['train']; va0, va1 = S['val']
    rate = X[tr0:tr1].mean(0).astype(np.float64)
    Ftr, gtr = front_end(X, tr0, tr1, rate, a.arm)
    Fva, gva = front_end(X, va0, va1, rate, a.arm)
    mu = Ftr.astype(np.float32).mean(0, dtype=np.float64); sd = Ftr.astype(np.float32).std(0, dtype=np.float64)
    sd = np.where(sd > 1e-6, sd, 1.0)
    ym, ys = Y[tr0:tr1].mean(0), Y[tr0:tr1].std(0)
    Ztr = ((Y[tr0:tr1] - ym)/ys).astype(np.float32); Yva = Y[va0:va1]
    torch.manual_seed(a.seed*100 + si); rng = np.random.default_rng(a.seed*100 + si + 1)
    net = build_member(Ftr.shape[1], a.d, a.levels, a.heads, a.max_lag, a.k_frac, a.dropout, mu, sd)
    params = int(sum(p.numel() for p in net.parameters()))
    footprint = int(sum(p.numel()*p.element_size() for p in net.parameters()) + sum(b.numel()*b.element_size() for b in net.buffers()))
    init = {n_: p.detach().clone() for n_, p in net.named_parameters() if n_ in ('enc.weight', 'levels.0.clock', 'head.weight')}
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    W = a.max_lag; Sx = a.window; per_step = a.batch*(Sx - W)
    steps_per_epoch = math.ceil((tr1 - tr0)/per_step); steps = a.epochs*steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    evals = sorted({max(1, round(steps*q/a.evals)) for q in range(1, a.evals + 1)})
    curve, preds, losses = [], {}, []
    hi = (tr1 - tr0) - Sx
    assert hi > BURN_IN, 'training block shorter than one window'
    for step in range(1, steps + 1):
        net.train()
        st = rng.integers(BURN_IN, hi + 1, a.batch)
        idx = st[:, None] + np.arange(Sx)[None]
        f = torch.from_numpy(Ftr[idx].astype(np.float32)); y = torch.from_numpy(Ztr[idx])
        out = net(f)
        loss = ((out[:, W:] - y[:, W:])**2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        losses.append(loss.item())
        if step in evals:
            p = predict_stream(net, Fva, a.levels, a.max_lag)*ys + ym
            r2, (r2x, r2y) = r2_np(p, Yva)
            curve.append(dict(step=step, epoch=round(step/steps_per_epoch, 2), r2=r2, r2_x=r2x, r2_y=r2y,
                              r2_official=r2_official(p, Yva), train_loss=float(np.mean(losses[-50:]))))
            preds[f'{name}__e{len(curve) - 1}'] = p.astype(np.float32)
            report(dict(stage='fit', arm=a.arm, seed=a.seed, session=name, step=step, of=steps, val_r2=round(r2, 4),
                        train_loss=round(curve[-1]['train_loss'], 4), elapsed_s=round(time.time() - t0)))
    moved = {n_: float((p.detach() - init[n_]).norm()) for n_, p in net.named_parameters() if n_ in init}
    active = float(X[va0:va1].sum(1).mean()); fired = float((X[va0:va1].cumsum(0) > 0).sum(1).mean())
    work = member_work(C, a.d, a.levels, a.heads, a.max_lag, a.k_frac, active, fired, a.arm)
    row = dict(session=name, channels=C, bins=dict(train=tr1 - tr0, val=va1 - va0, test_withheld=S['test_bins_withheld']),
               steps=steps, steps_per_epoch=steps_per_epoch, parameters=params, footprint_bytes=footprint,
               val_r2_curve=curve, val_r2_final=curve[-1]['r2'], val_r2_final_official=curve[-1]['r2_official'],
               best_eval=int(np.argmax([c['r2'] for c in curve])), parameter_movement=moved,
               gains_train=gtr, gains_val=gva, active_channels_per_bin=active, fired_channels_per_bin=fired,
               work_per_bin=work, work_val_block={k_: v*(va1 - va0) for k_, v in work.items()},
               velocity_train_mean=ym.tolist(), velocity_train_std=ys.tolist(), fit_s=round(time.time() - t0, 1))
    labels = {f'{name}__label': Yva.astype(np.float32)}
    del Ftr, Fva, X, Y, S, net, opt
    return row, preds, labels

def load_full(name):
    """The official arrays including the test block: X [T, C] uint8, Y [T, 2] float64; the fit block [0, te0) and the
    test block [te0, te1)."""
    ds = official_dataset(name)
    X = ds.samples.T.contiguous().numpy(); Y = ds.labels.T.contiguous().numpy()
    tr, va, te = (np.asarray(i, dtype=np.int64) for i in (ds.ind_train, ds.ind_val, ds.ind_test))
    assert X.shape[0] == Y.shape[0] and X.shape[1] == ds.input_feature_size
    for ix in (tr, va, te):
        assert len(ix) > 0 and np.all(np.diff(ix) == 1)
    assert tr[0] == 0 and tr[-1] + 1 == va[0] and va[-1] + 1 == te[0]
    assert bool(((X == 0) | (X == 1)).all())
    return dict(X=X.astype(np.uint8), Y=Y.astype(np.float64), fit=(0, int(va[-1]) + 1), test=(int(te[0]), int(te[-1]) + 1),
                channels=int(X.shape[1]))

def fit_test_session(a, name, si, report):
    import torch
    t0 = time.time()
    S = load_full(name); X, C = S['X'], S['channels']
    f0, f1 = S['fit']; t0b, t1b = S['test']
    Yfit = S['Y'][f0:f1].copy(); del S['Y']
    rate = X[f0:f1].mean(0).astype(np.float64)
    Ff, _ = front_end(X, f0, f1, rate, a.arm)
    Ft, gte = front_end(X, t0b, t1b, rate, a.arm)
    mu = Ff.astype(np.float32).mean(0, dtype=np.float64); sd = Ff.astype(np.float32).std(0, dtype=np.float64); sd = np.where(sd > 1e-6, sd, 1.0)
    ym, ys = Yfit.mean(0), Yfit.std(0)
    Z = ((Yfit - ym)/ys).astype(np.float32)
    torch.manual_seed(a.seed*100 + si); rng = np.random.default_rng(a.seed*100 + si + 1)
    net = build_member(Ff.shape[1], a.d, a.levels, a.heads, a.max_lag, a.k_frac, a.dropout, mu, sd)
    params = int(sum(p.numel() for p in net.parameters()))
    footprint = int(sum(p.numel()*p.element_size() for p in net.parameters()) + sum(b.numel()*b.element_size() for b in net.buffers()))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    W = a.max_lag; Sx = a.window; per_step = a.batch*(Sx - W)
    steps_per_epoch = math.ceil((f1 - f0)/per_step); steps = a.epochs*steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    hi = (f1 - f0) - Sx; losses = []
    for step in range(1, steps + 1):
        net.train()
        st = rng.integers(BURN_IN, hi + 1, a.batch)
        idx = st[:, None] + np.arange(Sx)[None]
        out = net(torch.from_numpy(Ff[idx].astype(np.float32)))
        loss = ((out[:, W:] - torch.from_numpy(Z[idx])[:, W:])**2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        losses.append(loss.item())
        if step % max(1, steps//8) == 0:
            report(dict(stage='fit-test', arm=a.arm, seed=a.seed, session=name, step=step, of=steps,
                        train_loss=round(float(np.mean(losses[-50:])), 4), elapsed_s=round(time.time() - t0)))
    pred = predict_stream(net, Ft, a.levels, a.max_lag)*ys + ym
    active = float(X[t0b:t1b].sum(1).mean()); fired = float((X[t0b:t1b].cumsum(0) > 0).sum(1).mean())
    work = member_work(C, a.d, a.levels, a.heads, a.max_lag, a.k_frac, active, fired, a.arm)
    row = dict(session=name, channels=C, bins=dict(fit=f1 - f0, test=t1b - t0b), steps=steps, steps_per_epoch=steps_per_epoch,
               parameters=params, footprint_bytes=footprint, train_loss_final=float(np.mean(losses[-50:])), gains_test=gte,
               active_channels_per_bin=active, fired_channels_per_bin=fired, work_per_bin=work,
               work_test_block={k_: v*(t1b - t0b) for k_, v in work.items()}, fit_s=round(time.time() - t0, 1))
    return row, {f'{name}__test_pred': pred.astype(np.float32)}, dict(net=net, ym=ym, ys=ys, rate=rate)
