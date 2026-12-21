"""Mackey-Glass (NeuroBench chaotic function prediction): the race-level forecaster, its training and its autonomous forecast.

Protocol (NeuroBench): the official series mg_<tau>.npy; repeat r = 0..29 cuts [int(37.5 r), int(37.5 r) + 1501); a model is
fitted on the repeat's 750 teacher-forced points (inputs x[0..749], labels x[1..750]), reads the first test input x[750] and then
feeds back its own predictions; the official SMAPE scores the 750 predictions of x[751..1500]; the score is the mean over the 30
repeats.
"""
import concurrent.futures as cf
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get('MG_DATA', Path(__file__).resolve().parents[3]/'data/mackey_glass'))
TRAIN, TEST, LYAP_PTS, REPEATS = 750, 750, 75, 30

def parse_list(spec, cast=int):
    out = []
    for part in str(spec).split(','):
        if '-' in part and cast is int:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(cast(part))
    return out

def official_offset(repeat):
    """The official start offset of a repeat in points: arange(0, 15, 0.5) * 75, truncated as the loader truncates."""
    import torch
    return int((torch.arange(0., 0.5*REPEATS, 0.5)*LYAP_PTS)[repeat].item())

def official_slice(tau, repeat, mode):
    if mode == 'dev' and tau == 17:
        raise SystemExit('development never loads the tau-17 evaluation series')
    series = np.load(DATA/f'mg_{tau}.npy')
    off = official_offset(repeat)
    part = series[off:off + TRAIN + TEST + 1].astype(np.float64)
    assert len(part) == TRAIN + TEST + 1, 'series too short for this repeat'
    return part

def smape_np(pred, target):
    """200 mean(|p - y| / (|p| + |y|)) in float64; NaN gives 200, as the official metric's nan_to_num."""
    p, y = np.asarray(pred, np.float64), np.asarray(target, np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = 200*np.mean(np.abs(p - y)/(np.abs(p) + np.abs(y)))
    return float(np.nan_to_num(v, nan=200.0))

def local_race(q, k, v, clock, L):
    """Position t races its candidates t-L..t (lags 0..L) at rate exp(q.k / sqrt(dh) + clock[head, lag]): the
    normalized rates weight the delivered values. Computed in blocks of L positions, each block against itself and the previous
    block; candidates before the stream start do not exist."""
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

def build_member(taps, taus, d, levels, heads, L, k_frac, dropout):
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

        def qkv_of(s, h):
            B, T, D = h.shape
            return s.qkv(s.n1(h)).view(B, T, 3, heads, D//heads).permute(2, 0, 3, 1, 4)

        def refine(s, h):
            u = torch.relu(s.up(s.n2(h)))
            if s.k < u.shape[-1]:
                u = u*(u >= u.topk(s.k, dim=-1).values[..., -1:])
            return h + s.drop(s.down(u))

        def forward(s, h):
            B, T, D = h.shape
            q, k, v = s.qkv_of(h)
            h = h + s.drop(s.out(local_race(q, k, v, s.clock, L).transpose(1, 2).reshape(B, T, D)))
            return s.refine(h), (k, v)

        def step(s, h, cache):
            """One new position h [B, 1, d] against the cached keys and values of the last <= L positions
            [B, H, n, dh] (or None at the stream start); returns the new state and the updated cache."""
            B, _, D = h.shape; dh = D//heads
            q, k, v = s.qkv_of(h)
            kc = k if cache is None else torch.cat([cache[0], k], 2)
            vc = v if cache is None else torch.cat([cache[1], v], 2)
            n = kc.shape[2]
            lag = torch.arange(n - 1, -1, -1)
            sc = torch.matmul(q, kc.transpose(-1, -2))/math.sqrt(dh) + s.clock[:, lag][None, :, None, :]
            a = torch.matmul(torch.softmax(sc, -1), vc)
            h = h + s.drop(s.out(a.transpose(1, 2).reshape(B, 1, D)))
            return s.refine(h), (kc[:, :, -L:], vc[:, :, -L:])

    class Member(nn.Module):
        def __init__(s):
            super().__init__()
            s.taps, s.taus, s.L = taps, tuple(taus), L
            s.lam_values = [math.exp(-1.0/t) for t in taus]
            s.register_buffer('lam', torch.tensor(s.lam_values, dtype=torch.float32))
            s.enc = nn.Linear(taps + len(taus), d)
            s.levels = nn.ModuleList([RaceLevel() for _ in range(levels)])
            s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, 1)

        def forward(s, f, return_cache=False):
            h = s.enc(f); caches = []
            for lv in s.levels:
                h, kv = lv(h); caches.append(kv)
            out = s.head(s.norm(h))[..., 0]
            return (out, caches) if return_cache else out

        def step(s, f, caches):
            h = s.enc(f); new = []
            for lv, c in zip(s.levels, caches):
                h, c2 = lv.step(h, c); new.append(c2)
            return s.head(s.norm(h))[:, 0, 0], new

        def feed(s, taps_state, tr_state, u_new):
            """Front-end update for one new input value u_new [B]: the tap buffer shifts in the new value,
            the traces decay and integrate it; returns the step's features [B, 1, taps + traces]."""
            lam = torch.tensor(s.lam_values, dtype=tr_state.dtype)[None]
            taps_state = torch.cat([u_new[:, None], taps_state[:, :-1]], 1)
            tr_state = lam*tr_state + (1 - lam)*u_new[:, None]
            return taps_state, tr_state, torch.cat([taps_state, tr_state], 1)[:, None]
    return Member()

def features_np(u, taps, taus, dtype=np.float32):
    """Front-end features of stream(s) u [..., T] from the stream start: the taps u(t-j), j < taps (zeros before
    the start), and the traces tr(t) = lam tr(t-1) + (1 - lam) u(t), tr(-1) = 0, one per time constant. Returns
    [..., T, taps + len(taus)] (float32 by default)."""
    from scipy.signal import lfilter
    u = np.asarray(u, np.float64); T = u.shape[-1]
    cols = []
    for j in range(taps):
        c = np.zeros_like(u); c[..., j:] = u[..., :T - j]; cols.append(c)
    for tau in taus:
        lam = math.exp(-1.0/tau)
        cols.append(lfilter([1 - lam], [1, -lam], u, axis=-1))
    return np.stack(cols, -1).astype(dtype)

def member_work(taps, taus, d, levels, heads, L, k_frac):
    """Work per predicted step of one forecaster at steady state. NeuroBench's definition counts the products of
    non-zero inputs and non-zero weights in Linear layers, biases excluded; the race arithmetic (q.k scores and value delivery)
    is not a NeuroBench layer and is reported separately, as are softmax, normalization and selection operations."""
    k = max(1, int(round(2*d*k_frac))); n = L + 1; nf = taps + len(taus)
    lin = nf*d + levels*(3*d*d + d*d + 2*d*d + k*d) + d
    race = levels*2*n*d
    softmax_ops = levels*3*n*heads
    front = 2*len(taus) + 1
    norm = levels*2*5*d + 5*d
    select = levels*2*d
    state_floats = levels*2*L*d + taps + len(taus)
    return dict(neurobench_effective_macs=float(lin), race_macs=float(race), softmax_ops=float(softmax_ops),
                front_end_ops=float(front), norm_and_select_ops=float(norm + select),
                total_ops=float(lin + race + softmax_ops + front + norm + select), state_floats=int(state_floats))

def member_cfg(a):
    return dict(taps=a.taps, taus=parse_list(a.taus_steps, float), d=a.d, levels=a.levels, heads=a.heads, L=a.race_window,
                k_frac=a.k_frac, dropout=a.dropout, lr=a.lr, weight_decay=a.weight_decay, steps=a.steps, batch=a.batch,
                noise=a.noise, warm=a.warm)

def make_net(c):
    return build_member(c['taps'], c['taus'], c['d'], c['levels'], c['heads'], c['L'], c['k_frac'], c['dropout'])

def train_member(u, c, seed, log=None):
    """Fit one forecaster on the standardized training-phase stream u[0..750]: inputs u[0..749], labels
    u[1..750]. Every step feeds `batch` noisy copies of the whole training stream (input noise s.d. c['noise']); the target is the
    clean next value as an increment from the noisy input, so the forecaster learns to return perturbed states to the trajectory."""
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 7919)
    sdelta = float(np.std(np.diff(u[:TRAIN + 1])))
    net = make_net(c); K, L = c['taps'], c['L']
    init = {n_: p.detach().clone() for n_, p in net.named_parameters() if n_ in ('enc.weight', 'levels.0.clock', 'head.weight')}
    target = torch.from_numpy(np.asarray(u[1:TRAIN + 1], np.float32))
    losses, roll_losses = [], []

    def run(steps, lr, roll):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=c['weight_decay'])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=max(0.1, 2.0/steps))
        B = c['batch']
        for step in range(steps):
            net.train()
            un = u[None, :TRAIN] + (rng.normal(0, c['noise'], (B, TRAIN)) if c['noise'] > 0 else 0.0)
            f = torch.from_numpy(features_np(un, K, c['taus']))
            unt = torch.from_numpy(un.astype(np.float32))
            y = (target[None] - unt)/sdelta
            out, caches = net(f, return_cache=True)
            loss = ((out[:, c['warm']:] - y[:, c['warm']:])**2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            losses.append(loss.item())
            if log and (step + 1) % max(1, steps//4) == 0:
                log(dict(step=step + 1, of=steps, roll=roll, loss=round(float(np.mean(losses[-20:])), 6),
                         roll_loss=(round(float(np.mean(roll_losses[-20:])), 6) if roll else None)))
    run(c['steps'], c['lr'], False)
    moved = {n_: float((p.detach() - init[n_]).norm()) for n_, p in net.named_parameters() if n_ in init}
    net.eval()
    return net, sdelta, dict(final_loss=float(np.mean(losses[-20:])),
                             final_roll_loss=(float(np.mean(roll_losses[-20:])) if roll_losses else None), moved=moved)

def parse_modes(spec):
    """Inference modes of the same weights: 'single' (one deterministic stream) or 'sSnX' (S streams, each
    feeding back its own forecast plus Gaussian noise of s.d. X in standardized units)."""
    out = []
    for m in spec.split(','):
        if m == 'single':
            out.append((m, 1, 0.0))
        else:
            S, X = m[1:].split('n'); out.append((m, int(S), float(X)))
    return out

def run_pool(tasks, fn, workers, report):
    ctx = mp.get_context('fork')
    out = []
    with cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(fn, t): t for t in tasks}
        for fu in cf.as_completed(futs):
            r = fu.result(); out.append(r)
            report({k: v for k, v in r.items() if k not in ('pred', 'preds', 'info')} | dict(done=len(out), of=len(tasks)))
    return out

def forecast_streams(net, u_warm, sdelta, streams=1, sigma=0.0, seed=0, n_pred=TEST):
    """Warm on u_warm = u[0..750] (the training inputs and the first test input), forecast u(751), then
    feed back: [S, n_pred] forecasts of u(751 ..). Stream s feeds back its own forecast plus Gaussian noise of s.d. sigma (none for
    a single stream); the first forecast is shared by the streams."""
    import torch
    assert len(u_warm) == TRAIN + 1
    K, S = net.taps, streams
    g = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        f = torch.from_numpy(features_np(u_warm[None], K, net.taus))
        out, caches = net(f, return_cache=True)
        cs = [(k[:, :, -net.L:].expand(S, -1, -1, -1).contiguous(), v[:, :, -net.L:].expand(S, -1, -1, -1).contiguous())
              for k, v in caches]
        tp, tr = f[:, -1, :K].expand(S, -1).contiguous(), f[:, -1, K:].expand(S, -1).contiguous()
        pred = (float(u_warm[-1]) + sdelta*out[:, -1]).expand(S).contiguous()
        preds = [pred.clone()]
        for _ in range(n_pred - 1):
            fed = pred if sigma == 0 else pred + sigma*torch.randn(S, generator=g)
            tp, tr, fn = net.feed(tp, tr, fed)
            o, cs = net.step(fn, cs)
            pred = fed + sdelta*o; preds.append(pred.clone())
    return torch.stack(preds, 1).double().numpy()

def combine(P, how):
    P = np.asarray(P, np.float64)
    if how == 'mean':
        return P.mean(0)
    raise ValueError(how)

def net_from_state(c, state):
    import torch
    net = make_net(c)
    net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in state.items()})
    net.eval()
    return net

def window_task(args):
    """One (tau, repeat, seed): fit on the repeat's 750 training points, then the streams of every inference
    mode in data units, and the fitted weights with the increment scale and the standardization."""
    import torch
    torch.set_num_threads(1)
    tau, repeat, seed, c, mode, modes = args
    t0 = time.time()
    raw = official_slice(tau, repeat, mode)
    mu, sd = raw[:TRAIN + 1].mean(), raw[:TRAIN + 1].std()
    u = (raw - mu)/sd
    net, sdelta, info = train_member(u[:TRAIN + 1], c, seed*1000 + repeat)
    streams = {name: forecast_streams(net, u[:TRAIN + 1], sdelta, S, X, seed=seed*100003 + repeat*101 + tau)*sd + mu
               for name, S, X in parse_modes(modes)}
    state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    return dict(tau=tau, repeat=repeat, seed=seed, streams=streams, state=state, sdelta=sdelta, mu=mu, sd=sd,
                params=int(sum(p.numel() for p in net.parameters())), buffers=int(sum(b.numel() for b in net.buffers())),
                info=info, wall_s=round(time.time() - t0, 1))

def infer_task(args):
    """The streams of every inference mode from saved weights, without refitting."""
    import torch
    torch.set_num_threads(1)
    tau, repeat, seed, c, mode, modes, state, sdelta, mu, sd = args
    t0 = time.time()
    raw = official_slice(tau, repeat, mode)
    u = (raw - mu)/sd
    net = net_from_state(c, state)
    streams = {name: forecast_streams(net, u[:TRAIN + 1], sdelta, S, X, seed=seed*100003 + repeat*101 + tau)*sd + mu
               for name, S, X in parse_modes(modes)}
    return dict(tau=tau, repeat=repeat, seed=seed, streams=streams, state=None, sdelta=sdelta, mu=mu, sd=sd,
                params=int(sum(p.numel() for p in net.parameters())), buffers=int(sum(b.numel() for b in net.buffers())),
                info={}, wall_s=round(time.time() - t0, 1))

def deployed_cost(c, modes_spec, n_members, params, buffers):
    """Work per predicted step and footprint of a model of n_members forecasters, each running the mode's S
    streams (float32 parameters, buffers and stream state)."""
    w = member_work(c['taps'], c['taus'], c['d'], c['levels'], c['heads'], c['L'], c['k_frac'])
    out = {}
    for name, S, X in parse_modes(modes_spec):
        k = n_members*S
        out[name] = dict(streams_total=k, neurobench_effective_macs=k*w['neurobench_effective_macs'], race_macs=k*w['race_macs'],
                         other_ops=k*(w['softmax_ops'] + w['front_end_ops'] + w['norm_and_select_ops']), total_ops=k*w['total_ops'],
                         footprint_bytes_float32=4*n_members*(params + buffers + S*w['state_floats']))
    return dict(member_work=w, by_mode=out)
