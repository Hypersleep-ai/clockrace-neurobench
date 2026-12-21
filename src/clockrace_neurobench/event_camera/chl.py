"""THU-EACT-50-CHL: the race front end and its two readouts.

Front end: every event races its ring of neighbouring pixels' latest same-polarity events (strictly earlier, lag within a declared
window); the winner gives the edge orientation, a least-squares plane through the candidates' times gives the motion direction
and the speed band. Each event increments a few counters addressed by its spatial cell and local motion feature (motion,
orientation, occupancy); region transition tables count how the dominant motion of each region changes over 30 ms windows; per
100 ms window, the same races give the per-window race maps. Mirrors and placement copies (shifted, scaled and cropped
copies whose races are computed afresh) enlarge the training set.

Readouts: the spatial readout (two 3 x 3 convolutions over the cell grid, 4 x 4 average pooling, a linear map to the 50 classes)
reads the counters; the temporal member (a shared convolutional encoder per window, a stack of race levels with learned lag clocks
and k-winner refiners over the windows, a window class law per window) reads the per-window race maps, and its clip law is the
normalised geometric mean of the window laws.
"""
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('CHL_ROOT', Path(__file__).resolve().parents[3]))
DATA = Path(os.environ.get('CHL_DATA', ROOT/'data/thu_eact50_chl/THU-EACT-50-CHL'))
CACHE = Path(os.environ.get('CHL_CACHE', ROOT/'data/thu_eact50_chl/race_cache'))

W, H = 346, 260

CLASSES = 50

DIRS = 8

TBITS = 40

MAP_CH = DIRS*2 + 4 + 1

FOLDS = 7

FRONT_END = dict(radius=2, window_us=50_000, fast_us=None, cell_px=16, region_px=32, window_ms=30, min_votes=8)

MIRROR_LABEL = np.arange(CLASSES)

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def train_list():
    """The official training list: (file name, label, subject, camera) per clip; subjects 8-21."""
    rows = []
    for line in (DATA/'train.txt').read_text().split('\n'):
        if not line.strip():
            continue
        f, lab = line.split()
        name = f.split('/')[-1]
        a, p, c = map(int, re.search(r'A(\d+)P(\d+)C(\d+)-', name).groups())
        rows.append((name, int(lab), p, c))
    subjects = sorted({r[2] for r in rows})
    assert subjects == list(range(8, 22)), f'unexpected training subjects {subjects}'
    return rows

def read_clip(name):
    """Events of one clip as integer arrays in file order: x, y, polarity 0/1, t in microseconds from the clip start."""
    arr = np.load(DATA/name)
    assert arr.ndim == 2 and arr.shape[1] == 4
    x, y, t, p = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    assert np.all(t == np.round(t)) and np.all(np.diff(t) >= 0), f'{name}: timestamps must be sorted integers'
    x, y, t, p = x.astype(np.int16), y.astype(np.int16), t.astype(np.int64), p.astype(np.int8)
    assert x.min() >= 0 and x.max() < W and y.min() >= 0 and y.max() < H and set(np.unique(p).tolist()) <= {0, 1}
    return x, y, p, t

def subject_folds(subjects):
    order = sorted(set(subjects.tolist()))
    rank = {u: i for i, u in enumerate(order)}
    return np.array([rank[u] % FOLDS for u in subjects.tolist()])

def ring(radius):
    off = [(dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1) if (dx, dy) != (0, 0)]
    dirs = [int(round(math.atan2(-dy, -dx)/(2*math.pi/DIRS))) % DIRS for dx, dy in off]
    return np.array(off, dtype=np.int64), np.array(dirs, dtype=np.int64)

def frame(w, h, cfg):
    """The padded frame: width and height rounded up to multiples of the region size, the padding split equally left
    and right, so that the horizontal mirror maps cells and regions exactly."""
    q = cfg['region_px']; wp = -(-w//q)*q; hp = -(-h//q)*q
    assert (wp - w) % 2 == 0, 'mirror exactness needs an even horizontal padding'
    assert q % cfg['cell_px'] == 0
    return dict(W=w, H=h, Wp=wp, Hp=hp, px=(wp - w)//2, py=(hp - h)//2, gx=wp//cfg['cell_px'], gy=hp//cfg['cell_px'],
                rgx=wp//q, rgy=hp//q)

def race_events(x, y, p, t, cfg, fr):
    """The race of every event on a W x H sensor: each event races its ring of neighbouring pixels' latest
    same-polarity events (strictly earlier, lag <= window_us), found by a search over the events sorted by pixel, polarity and time.
    The winner (smallest lag) gives the edge orientation; the least-squares plane of the candidates' times over their offsets gives
    the motion direction and the speed band. Returns the per-event features and the work counts."""
    n = len(t); w_, h_ = fr['W'], fr['H']
    off, _ = ring(cfg['radius'])
    t0 = t - t[0]
    xi, yi, pi = x.astype(np.int64), y.astype(np.int64), p.astype(np.int64)
    pix = (xi*h_ + yi)*2 + pi
    keys = np.sort((pix << TBITS) | t0)
    big = np.iinfo(np.int64).max
    best = np.full(n, big, dtype=np.int64); win = np.zeros(n, dtype=np.int64)
    cnt = np.zeros(n); sxx = np.zeros(n); sxy = np.zeros(n); syy = np.zeros(n); sxt = np.zeros(n); syt = np.zeros(n)
    for k, (dx, dy) in enumerate(off):
        nx = xi + dx; ny = yi + dy
        inside = (nx >= 0) & (nx < w_) & (ny >= 0) & (ny < h_)
        qpix = (np.clip(nx, 0, w_ - 1)*h_ + np.clip(ny, 0, h_ - 1))*2 + pi
        idx = np.searchsorted(keys, (qpix << TBITS) | t0, side='left') - 1
        hit = inside & (idx >= 0)
        prev = keys[np.maximum(idx, 0)]
        hit &= (prev >> TBITS) == qpix
        lag = np.where(hit, t0 - (prev & ((1 << TBITS) - 1)), big)
        better = lag < best
        best = np.where(better, lag, best); win = np.where(better, k, win)
        v = lag <= cfg['window_us']; tau = np.where(v, -lag, 0).astype(np.float64)
        cnt += v; sxx += v*dx*dx; sxy += v*dx*dy; syy += v*dy*dy; sxt += dx*tau; syt += dy*tau
    raced = best <= cfg['window_us']
    det = sxx*syy - sxy*sxy
    fitted = raced & (cnt >= 3) & (det > 0.5)
    safe = np.where(fitted, det, 1.0)
    a = (syy*sxt - sxy*syt)/safe; b = (sxx*syt - sxy*sxt)/safe
    slope = np.hypot(a, b)
    fitted &= slope > 0
    direction = np.mod(np.rint(np.arctan2(b, a)/(2*np.pi/DIRS)).astype(np.int64), DIRS)
    band = (slope > cfg['fast_us']).astype(np.int64)
    cell = ((xi + fr['px']) // cfg['cell_px'])*fr['gy'] + ((yi + fr['py']) // cfg['cell_px'])
    wx, wy = off[win, 0], off[win, 1]
    orient = np.mod(np.rint(np.arctan2(wy, wx)/(np.pi/4)).astype(np.int64), 4)
    work = dict(events=int(n), neighbour_reads=int(n*len(off)), races_won=int(raced.sum()), motion_fits=int(fitted.sum()),
                memory_increments=int(n + raced.sum() + fitted.sum()))
    return dict(raced=raced, fitted=fitted, direction=direction, band=band, orient=orient, cell=cell, pol=pi, t0=t0,
                slope=slope), work

def transitions(x, y, fitted, direction, t0, cfg, fr):
    """Region transition tables: per region and 30 ms window the dominant motion direction of the fitted events
    (when at least min_votes vote; ties to the lowest index), and per region the counts of consecutive dominant directions."""
    rgx, rgy, q = fr['rgx'], fr['rgy'], cfg['region_px']
    w = (t0 // (cfg['window_ms']*1000)).astype(np.int64); nw = int(w.max()) + 1
    region = ((x.astype(np.int64) + fr['px']) // q)*rgy + ((y.astype(np.int64) + fr['py']) // q)
    votes = np.bincount(((region*nw + w)*DIRS + direction)[fitted], minlength=rgx*rgy*nw*DIRS).reshape(rgx*rgy, nw, DIRS)
    total = votes.sum(-1); winner = votes.argmax(-1); voted = total >= cfg['min_votes']
    table = np.zeros((rgx*rgy, DIRS, DIRS))
    for r in np.flatnonzero(voted.sum(1) > 1):
        seq = winner[r][voted[r]]
        table[r] += np.bincount(seq[:-1]*DIRS + seq[1:], minlength=DIRS*DIRS).reshape(DIRS, DIRS)
    return table, int(voted.sum())

def bag_state(ev, x, y, events, cfg, fr):
    """The clip's counter state: square-root fractions of the motion (cell, direction, polarity, band),
    orientation (cell, 4 orientations, polarity) and occupancy (cell, polarity) counters, then the regions' transition fractions."""
    gc = fr['gx']*fr['gy']
    cell, d, pi, band, fitted, raced = ev['cell'], ev['direction'], ev['pol'], ev['band'], ev['fitted'], ev['raced']
    motion = np.bincount((((cell*DIRS + d)*2 + pi)*2 + band)[fitted], minlength=gc*DIRS*2*2).astype(np.float64)
    orientation = np.bincount(((cell*4 + ev['orient'])*2 + pi)[raced], minlength=gc*4*2).astype(np.float64)
    occupancy = np.bincount(cell*2 + pi, minlength=gc*2).astype(np.float64)
    table, voted = transitions(x, y, fitted, d, ev['t0'], cfg, fr)
    feat = np.sqrt(np.concatenate([motion, orientation, occupancy])/max(1, events))
    return np.concatenate([feat, np.sqrt(table.ravel()/max(1.0, table.sum()))]), int(voted), int(table.sum())

def window_maps(ev, cfg, map_ms, fr):
    """Per-window counts [windows, 21, cells] (uint16): motion (direction x band) of the fitted events,
    orientation of the raced events, occupancy of every event; both polarities."""
    cells = fr['gx']*fr['gy']
    w = (ev['t0'] // (map_ms*1000)).astype(np.int64); nw = int(w.max()) + 1
    f, r = ev['fitted'], ev['raced']
    idx = np.concatenate([((w*MAP_CH + ev['direction']*2 + ev['band'])*cells + ev['cell'])[f],
                          ((w*MAP_CH + DIRS*2 + ev['orient'])*cells + ev['cell'])[r],
                          (w*MAP_CH + MAP_CH - 1)*cells + ev['cell']])
    counts = np.bincount(idx, minlength=nw*MAP_CH*cells)
    return np.minimum(counts, 65535).astype(np.uint16).reshape(nw, MAP_CH, cells)

def map_mirror(fr):
    """Channel and cell index each mirrored map reads from: x flips; directions and orientations mirror; band and occupancy stay."""
    gx, gy = fr['gx'], fr['gy']
    ch = [((4 - d) % DIRS)*2 + b for d in range(DIRS) for b in range(2)] + [DIRS*2 + (4 - j) % 4 for j in range(4)] + [MAP_CH - 1]
    cx, cy = np.meshgrid(np.arange(gx), np.arange(gy), indexing='ij')
    return np.array(ch), ((gx - 1 - cx)*gy + cy).ravel()

def layout(fr):
    gc = fr['gx']*fr['gy']
    return gc*DIRS*2*2, gc*4*2, gc*2

def state_mirror_permutation(fr):
    """The counter-state index each mirrored index reads from (cells, regions, directions and orientations mirrored)."""
    gx, gy, rgx, rgy = fr['gx'], fr['gy'], fr['rgx'], fr['rgy']
    nm, no, nc = layout(fr)
    cx, cy, d, p, b = np.meshgrid(np.arange(gx), np.arange(gy), np.arange(DIRS), np.arange(2), np.arange(2), indexing='ij')
    src_m = (((((gx - 1 - cx)*gy + cy)*DIRS + (4 - d) % DIRS)*2 + p)*2 + b).ravel()
    cx, cy, j, p = np.meshgrid(np.arange(gx), np.arange(gy), np.arange(4), np.arange(2), indexing='ij')
    src_o = nm + ((((gx - 1 - cx)*gy + cy)*4 + (4 - j) % 4)*2 + p).ravel()
    cx, cy, p = np.meshgrid(np.arange(gx), np.arange(gy), np.arange(2), indexing='ij')
    src_c = nm + no + (((gx - 1 - cx)*gy + cy)*2 + p).ravel()
    n1 = nm + no + nc
    r, a, b = np.meshgrid(np.arange(rgx*rgy), np.arange(DIRS), np.arange(DIRS), indexing='ij')
    rx, ry = r // rgy, r % rgy
    src_t = n1 + ((((rgx - 1 - rx)*rgy + ry)*DIRS + (4 - a) % DIRS)*DIRS + (4 - b) % DIRS).ravel()
    perm = np.concatenate([src_m, src_o, src_c, src_t])
    assert sorted(perm.tolist()) == list(range(len(perm)))
    return perm

def conv_maps(X, fr, cfg):
    """The counter state as maps on the cell grid: motion 32, orientation 8, occupancy 2, transitions 64 channels."""
    gx, gy, rgx, rgy = fr['gx'], fr['gy'], fr['rgx'], fr['rgy']
    nm, no, nc = layout(fr); n = len(X)
    m = X[:, :nm].reshape(n, gx, gy, DIRS*2*2).transpose(0, 3, 1, 2)
    o = X[:, nm:nm + no].reshape(n, gx, gy, 8).transpose(0, 3, 1, 2)
    c = X[:, nm + no:nm + no + nc].reshape(n, gx, gy, 2).transpose(0, 3, 1, 2)
    f = cfg['region_px'] // cfg['cell_px']
    tr = X[:, nm + no + nc:].reshape(n, rgx, rgy, DIRS*DIRS).transpose(0, 3, 1, 2)
    return np.concatenate([m, o, c, np.repeat(np.repeat(tr, f, axis=2), f, axis=3)], axis=1)

def copy_events(x, y, p, t, rng, a):
    """One placement copy: a kept fraction of the duration in [crop, 1], a shift (sx, sy) up to (shift_x, shift_y)
    px and a scale in [1/scale, scale] about the clip's mean position; events leaving the sensor are dropped."""
    dur = int(t[-1] - t[0]); keep = rng.uniform(a.crop, 1.0); s0 = t[0] + int(rng.uniform(0, 1 - keep)*dur); s1 = s0 + int(keep*dur)
    sx = int(rng.integers(-a.shift_x, a.shift_x + 1)); sy = int(rng.integers(-a.shift_y, a.shift_y + 1))
    s = float(np.exp(rng.uniform(-math.log(a.scale), math.log(a.scale)))) if a.scale > 1 else 1.0
    i, j = np.searchsorted(t, s0, 'left'), np.searchsorted(t, s1, 'left')
    xs, ys = x[i:j].astype(np.float64), y[i:j].astype(np.float64)
    if len(xs) == 0:
        return None
    cx, cy = float(x.mean()), float(y.mean())
    xs = np.rint(cx + s*(xs - cx)) + sx; ys = np.rint(cy + s*(ys - cy)) + sy
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    if ok.sum() < 2:
        return None
    return xs[ok].astype(np.int16), ys[ok].astype(np.int16), p[i:j][ok], t[i:j][ok], dict(keep=keep, sx=sx, sy=sy, scale=s)

def clip_outputs(job):
    """The original and the placement copies of one clip (one worker job): counter states, per-window maps and work counts."""
    idx, name, label, subject, cfg, a = job
    fr = frame(W, H, cfg)
    x, y, p, t = read_clip(name)
    res = []
    rng = np.random.default_rng([a.aug_seed, idx])
    for k in range(a.aug + 1):
        if k == 0:
            xs, ys, ps, ts, info = x, y, p, t, None
        else:
            c = copy_events(x, y, p, t, rng, a)
            if c is None:
                continue
            xs, ys, ps, ts, info = c
        ev, w1 = race_events(xs, ys, ps, ts, cfg, fr)
        f, voted, ntr = bag_state(ev, xs, ys, w1['events'], cfg, fr)
        m = window_maps(ev, cfg, a.map_ms, fr)
        w1['memory_increments'] += ntr
        res.append(dict(kind='train' if k == 0 else 'aug', X=f.astype(np.float32), maps=m, events=w1['events'], work=w1,
                        windows_voted=voted, transitions=ntr, copy=info))
    return idx, label, subject, res

def cache_name(cfg, a, kind, shard):
    base = 'v1_r{radius}_w{window_us}_f{fast_us}_c{cell_px}_g{region_px}_t{window_ms}_m{min_votes}'.format(**cfg) + f'_p{a.map_ms}'
    if kind == 'aug':
        base += f'_a{a.aug}_x{a.shift_x}_y{a.shift_y}_s{a.scale}_k{a.crop}_z{a.aug_seed}'
    return CACHE/f'{kind}_{base}_shard{shard[0]}of{shard[1]}.npz'

def build_shard(cfg, a, shard):
    k, n = shard
    paths = {kind: cache_name(cfg, a, kind, shard) for kind in ('train', 'aug')}
    if all(q.exists() for q in paths.values()):
        print(json.dumps(dict(stage='cache', shard=shard, exists=True))); return
    rows = train_list()
    jobs = [(i, name, lab, subj, cfg, a) for i, (name, lab, subj, cam) in enumerate(rows) if i % n == k]
    out = {kind: dict(X=[], y=[], subjects=[], clip=[], maps=[], windows=[], events=[]) for kind in ('train', 'aug')}
    work = {kind: dict(clips=0, events=0, neighbour_reads=0, races_won=0, motion_fits=0, memory_increments=0, windows_voted=0,
                       transitions=0, map_windows=0) for kind in ('train', 'aug')}
    started = time.time(); done = 0
    if a.procs > 1:
        import multiprocessing as mp
        pool = mp.get_context('fork').Pool(a.procs)
        results = pool.imap(clip_outputs, jobs, chunksize=1)
    else:
        pool = None; results = map(clip_outputs, jobs)
    for idx, label, subject, res in results:
        for r in res:
            o = out[r['kind']]; o['X'].append(r['X']); o['y'].append(label); o['subjects'].append(subject); o['clip'].append(idx)
            o['maps'].append(r['maps']); o['windows'].append(len(r['maps'])); o['events'].append(r['events'])
            wk = work[r['kind']]; wk['clips'] += 1; wk['windows_voted'] += r['windows_voted']; wk['transitions'] += r['transitions']
            wk['map_windows'] += len(r['maps'])
            for key in ('events', 'neighbour_reads', 'races_won', 'motion_fits', 'memory_increments'):
                wk[key] += r['work'][key]
        done += 1
        if done % 50 == 0 or done == len(jobs):
            print(json.dumps(dict(stage='cache', shard=shard, clips=done, of=len(jobs), copies=work['aug']['clips'],
                                  elapsed_s=round(time.time() - started))), flush=True)
    if pool is not None:
        pool.close(); pool.join()
    CACHE.mkdir(parents=True, exist_ok=True)
    for kind, o in out.items():
        tmp = paths[kind].with_suffix('.tmp.npz')
        np.savez_compressed(tmp, X=np.stack(o['X']), y=np.array(o['y']), subjects=np.array(o['subjects']), clip=np.array(o['clip']),
                            maps=np.concatenate(o['maps']), windows=np.array(o['windows']), events=np.array(o['events']),
                            work=json.dumps(work[kind]), config=json.dumps(cfg))
        os.replace(tmp, paths[kind])
    print(json.dumps(dict(stage='cache', shard=shard, work=work, wall_s=round(time.time() - started),
                          files={str(q.name): sha_file(q) for q in paths.values()})), flush=True)

def load_cache(cfg, a, kind, with_maps, with_x=True):
    """Merge the shards of one kind (originals or copies) in clip order. With maps: one int16 array of every window
    ('flat') and each row's window offset into it ('off')."""
    parts = sorted(CACHE.glob(cache_name(cfg, a, kind, (0, 1)).name.replace('_shard0of1.npz', '_shard*of*.npz')))
    counts = {int(q.name.rsplit('of', 1)[1].split('.')[0]) for q in parts}
    assert parts and len(counts) == 1 and len(parts) == next(iter(counts)), f'incomplete shards for {kind}: {[q.name for q in parts]}'
    zs = [np.load(q) for q in parts]
    clip = np.concatenate([z['clip'] for z in zs]); order = np.argsort(clip, kind='stable')
    keys = ('y', 'subjects', 'clip', 'windows', 'events') + (('X',) if with_x else ())
    res = {key: np.concatenate([z[key] for z in zs])[order] for key in keys}
    res['work'] = {key: sum(json.loads(str(z['work']))[key] for z in zs) for key in json.loads(str(zs[0]['work']))}
    if with_maps:
        total = int(sum(int(z['windows'].sum()) for z in zs))
        cells = frame(W, H, cfg)['gx']*frame(W, H, cfg)['gy']
        flat = np.empty((total, MAP_CH, cells), dtype=np.int16); off_shard = []; pos = 0
        for z in zs:
            m = z['maps']
            assert int(m.max(initial=0)) < 32768, 'a window count exceeds the int16 store'
            flat[pos:pos + len(m)] = m; w = z['windows']
            off_shard.append(pos + np.concatenate([[0], np.cumsum(w)[:-1]])); pos += len(m)
            del m
        res['flat'] = flat; res['off'] = np.concatenate(off_shard)[order]
    return res

def fit_spatial(Xf, yf, evals, fr, cfg, hidden, seed, weight_decay, epochs, dev):
    """The spatial readout: two 3 x 3 convolutions over the cell grid, 4 x 4 average pooling, dropout, a linear
    map to the classes; AdamW, batches of 128; returns the class probabilities of each evaluation set and the parameter count."""
    import torch
    torch.manual_seed(seed)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6

    def to_maps(X):
        n_ch = 32 + 8 + 2 + DIRS*DIRS
        T_ = torch.empty((len(X), n_ch, fr['gx'], fr['gy']), dtype=torch.float32, device=dev)
        for i in range(0, len(X), 2048):
            T_[i:i + 2048] = torch.from_numpy(conv_maps((X[i:i + 2048] - mu)/sd, fr, cfg).astype(np.float32)).to(dev)
        return T_
    A = to_maps(Xf); ya = torch.tensor(yf, device=dev)
    net = torch.nn.Sequential(torch.nn.Conv2d(A.shape[1], hidden, 3, padding=1), torch.nn.ReLU(),
                              torch.nn.Conv2d(hidden, hidden, 3, padding=1), torch.nn.ReLU(),
                              torch.nn.AdaptiveAvgPool2d(4), torch.nn.Flatten(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(hidden*16, CLASSES)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(A), generator=gen).split(128):
            idx = idx.to(dev)
            opt.zero_grad(); torch.nn.functional.cross_entropy(net(A[idx]), ya[idx]).backward(); opt.step()
    net.eval(); out = []
    with torch.no_grad():
        for X in evals:
            B = to_maps(X)
            out.append(torch.cat([net(B[i:i + 256]).softmax(1) for i in range(0, len(B), 256)]).double().cpu().numpy())
    return out, int(sum(q.numel() for q in net.parameters()))

def temporal_model(d, levels, heads, enc, max_lag, k_frac, dropout):
    """The temporal member: a shared convolutional encoder per window, race levels over the windows, a class law per window."""
    import torch
    nn = torch.nn

    class RaceLevel(nn.Module):
        """Each head races the window itself and every earlier window at rate
        exp(q.k / sqrt(dh) + clock[head, lag]); the normalised rates weight the delivered values. A k-winner refiner follows: only the
        top k of its units fire."""
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.out = nn.Linear(d, 3*d), nn.Linear(d, d)
            self.clock = nn.Parameter(torch.zeros(heads, max_lag + 1))
            self.up, self.down = nn.Linear(d, 2*d), nn.Linear(2*d, d)
            self.k = max(1, int(round(2*d*k_frac))); self.drop = nn.Dropout(dropout)

        def forward(self, h):
            B, T, D = h.shape; dh = D // heads
            q, k, v = self.qkv(self.n1(h)).view(B, T, 3, heads, dh).permute(2, 0, 3, 1, 4)
            lag = torch.arange(T, device=h.device)[:, None] - torch.arange(T, device=h.device)[None, :]
            bias = self.clock[:, lag.clamp(0, max_lag)].masked_fill(lag < 0, float('-inf'))
            att = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
            h = h + self.drop(self.out(att.transpose(1, 2).reshape(B, T, D)))
            u = torch.relu(self.up(self.n2(h)))
            if self.k < u.shape[-1]:
                u = u*(u >= u.topk(self.k, dim=-1).values[..., -1:])
            return h + self.drop(self.down(u))

    class Temporal(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Conv2d(MAP_CH, enc, 3, padding=1), nn.ReLU(), nn.Conv2d(enc, enc, 3, padding=1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Dropout(dropout), nn.Linear(enc*16, d))
            self.levels = nn.ModuleList([RaceLevel() for _ in range(levels)])
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, CLASSES)

        def forward(self, maps):
            B, T = maps.shape[:2]
            h = self.enc(maps.flatten(0, 1)).view(B, T, -1)
            for level in self.levels:
                h = level(h)
            return self.head(self.norm(h))
    return Temporal()

def temporal_work(windows, d, levels, enc, k_frac, cells):
    """Multiply-adds of the temporal member for one clip of `windows` windows (dense count of the encoder)."""
    per_window_enc = cells*(MAP_CH*enc*9 + enc*enc*9) + enc*16*d
    k = max(1, int(round(2*d*k_frac)))
    per_window_level = 4*d*d + d*2*d + k*d
    race = levels*sum(2*d*(w + 1) for w in range(windows))
    return int(windows*(per_window_enc + levels*per_window_level + d*CLASSES) + race)

class MapStore:
    """Ragged per-clip maps packed as int16 [windows, 21, cells] with each clip's window offset; on the GPU when they
    fit under device_gib, else in host memory, gathered per batch."""
    def __init__(self, flat, off, w, events, labels, dev, device_gib):
        import torch
        flat = torch.from_numpy(flat) if isinstance(flat, np.ndarray) else flat
        self.on_device = dev.type == 'cuda' and flat.numel()*2 < device_gib*2**30
        self.flat = flat.to(dev) if self.on_device else flat
        self.off, self.w = torch.tensor(np.asarray(off), dtype=torch.long), torch.tensor(np.asarray(w), dtype=torch.long)
        self.scale = torch.tensor(np.asarray(w)/np.maximum(events, 1), dtype=torch.float32, device=dev)
        self.y = torch.tensor(labels, device=dev); self.dev = dev; self.n = len(w)

    @staticmethod
    def from_list(maps_list, events, labels, dev, device_gib):
        for m in maps_list:
            assert int(m.max(initial=0)) < 32768, 'a window count exceeds the int16 store'
        w = np.array([len(m) for m in maps_list]); off = np.concatenate([[0], np.cumsum(w)[:-1]])
        return MapStore(np.concatenate(maps_list).astype(np.int16), off, w, events, labels, dev, device_gib)

    def gather(self, idx):
        """The int16 windows of clips idx [B, T, 21, cells] (T = the longest clip) and the valid mask."""
        import torch
        idx_c = idx.cpu()
        T = int(self.w[idx_c].max())
        pos = (self.off[idx_c][:, None] + torch.arange(T)[None, :]).clamp(max=self.flat.shape[0] - 1)
        valid = torch.arange(T)[None, :] < self.w[idx_c][:, None]
        if self.on_device:
            return self.flat[pos.to(self.flat.device)], valid
        out = torch.empty((len(idx_c), T) + tuple(self.flat.shape[1:]), dtype=self.flat.dtype, pin_memory=self.dev.type == 'cuda')
        torch.index_select(self.flat.view(self.flat.shape[0], -1), 0, pos.flatten(), out=out.view(len(idx_c)*T, -1))
        return out, valid

    def raw(self, idx, pre=None):
        """The windows of clips idx as float counts on the device and the valid mask."""
        m, valid = pre if pre is not None else self.gather(idx)
        return m.to(self.dev, non_blocking=True).float(), valid.to(self.dev)

def _prefetch(plan, stores, depth=2):
    """A background thread gathers the next batches of host-memory stores while the device computes; values are unchanged."""
    import collections
    import threading

    class Pending:
        def __init__(self, depth):
            self.items, self.ready, self.room = collections.deque(), threading.Semaphore(0), threading.Semaphore(depth)

        def put(self, item):
            self.room.acquire()
            self.items.append(item)
            self.ready.release()

        def get(self):
            self.ready.acquire()
            item = self.items.popleft()
            self.room.release()
            return item
    q = Pending(depth)

    def work():
        try:
            for groups in plan:
                q.put([None if stores[s].on_device else stores[s].gather(idx) for s, mir, idx in groups])
        except BaseException as e:
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    return q

def train_temporal(fr, stores, items, evals, a, log):
    """One fit of the temporal member: standardise over the fitting windows (originals and mirrors), AdamW with a
    one-cycle schedule over length-bucketed batches, every window trained on the clip's class. Each evaluated clip's law is the
    normalised geometric mean of its windows' laws (with the laws of its first tau seconds)."""
    import torch
    dev = stores[0].dev; gx, gy = fr['gx'], fr['gy']; cells = gx*gy
    ch_src, cell_src = map_mirror(fr)
    ch_src_t = torch.tensor(ch_src, device=dev); cell_src_t = torch.tensor(cell_src, device=dev)
    mirror_label = torch.tensor(MIRROR_LABEL, device=dev)

    def batch(store, idx, mirror, mu=None, sd=None, pre=None):
        m, valid = store.raw(idx, pre)
        m = torch.sqrt(m*store.scale[idx.to(dev)][:, None, None, None])*valid[..., None, None]
        if mirror:
            m = m[:, :, ch_src_t][:, :, :, cell_src_t]
        if mu is not None:
            m = (m - mu)/sd*valid[..., None, None]
        return m.view(len(idx), m.shape[1], MAP_CH, gx, gy), valid

    s1 = torch.zeros(MAP_CH, cells, device=dev, dtype=torch.float64); s2 = torch.zeros_like(s1); cnt = 0
    for si, store in enumerate(stores):
        ids = np.array(sorted({i for s, i, _ in items if s == si}))
        if not len(ids):
            continue
        for chunk in np.array_split(ids, max(1, len(ids)//128)):
            for mir in (False, True):
                m, valid = batch(store, torch.tensor(chunk), mir)
                mv = m.view(m.shape[0], m.shape[1], MAP_CH, cells)[valid].double()
                s1 += mv.sum(0); s2 += (mv*mv).sum(0); cnt += mv.shape[0]
    mu = (s1/cnt).float().view(1, 1, MAP_CH, cells)
    sd = ((s2/cnt - (s1/cnt)**2).clamp_min(0).sqrt().float() + 1e-3).view(1, 1, MAP_CH, cells)

    def batch_n(store, idx, mirror, pre=None):
        m, valid = batch(store, idx, mirror, pre=pre)
        m = m.view(m.shape[0], m.shape[1], MAP_CH, cells)
        return ((m - mu)/sd*valid[..., None, None]).view(m.shape[0], m.shape[1], MAP_CH, gx, gy), valid

    net = temporal_model(a.d, a.levels, a.heads, a.enc, a.max_lag, a.k_frac, a.dropout).to(dev)
    params = int(sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs*math.ceil(len(items)/a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    gen = torch.Generator(device='cpu').manual_seed(a.seed)
    lengths = np.array([int(stores[s].w[i]) for s, i, _ in items])
    started = time.time(); step_times = []
    for epoch in range(a.epochs):
        net.train()
        order = torch.randperm(len(items), generator=gen).numpy()
        blocks = [order[j:j + 50*a.batch] for j in range(0, len(order), 50*a.batch)]
        batches = [b[np.argsort(lengths[b], kind='stable')][q:q + a.batch] for b in blocks for q in range(0, len(b), a.batch)]
        tot = 0.0
        plan = []
        for bi in torch.randperm(len(batches), generator=gen).numpy():
            groups = []
            for s in range(len(stores)):
                for mir in (0, 1):
                    part = [items[j][1] for j in batches[bi] if items[j][0] == s and items[j][2] == mir]
                    if part:
                        groups.append((s, mir, torch.tensor(part)))
            plan.append(groups)
        ahead = _prefetch(plan, stores) if a.prefetch else None
        for groups in plan:
            t_step = time.time()
            pres = ahead.get() if ahead is not None else [None]*len(groups)
            if isinstance(pres, BaseException):
                raise pres
            ms, vs, labs = [], [], []
            for (s, mir, idx), pre in zip(groups, pres):
                m, valid = batch_n(stores[s], idx, bool(mir), pre=pre)
                lab = stores[s].y[idx.to(dev)]
                ms.append(m); vs.append(valid); labs.append(mirror_label[lab] if mir else lab)
            T = max(m.shape[1] for m in ms)
            m = torch.cat([torch.nn.functional.pad(q, (0, 0, 0, 0, 0, 0, 0, T - q.shape[1])) for q in ms])
            valid = torch.cat([torch.cat([v, torch.zeros(v.shape[0], T - v.shape[1], dtype=torch.bool, device=dev)], 1) for v in vs])
            lab = torch.cat(labs)
            opt.zero_grad()
            logits = net(m)
            ce = torch.nn.functional.cross_entropy(logits.reshape(-1, CLASSES), lab[:, None].expand(-1, logits.shape[1]).reshape(-1),
                                                   reduction='none').view(valid.shape)
            loss = ((ce*valid).sum(1)/valid.sum(1)).sum()
            (loss/len(lab)).backward(); opt.step(); sched.step(); tot += float(loss.detach())
            step_times.append(time.time() - t_step)
        if epoch % 5 == 4 or epoch == a.epochs - 1:
            log(dict(stage='temporal', seed=a.seed, epoch=epoch + 1, loss=round(tot/len(items), 4), elapsed_s=round(time.time() - started),
                     s_per_step=round(float(np.mean(step_times[-50:])), 4)))
    net.eval(); outs = []
    with torch.no_grad():
        for store, ids in evals:
            law = np.zeros((len(ids), CLASSES)); prefix = {tau: np.zeros((len(ids), CLASSES)) for tau in a.taus}
            for chunk in np.array_split(np.arange(len(ids)), max(1, len(ids)//64)):
                idx = torch.tensor(ids[chunk])
                m, valid = batch_n(store, idx, False)
                lp = torch.log_softmax(net(m).double(), -1)*valid[..., None]
                n_w = valid.sum(1, keepdim=True).double()
                law[chunk] = torch.softmax(lp.sum(1)/n_w, -1).cpu().numpy()
                cum = lp.cumsum(1)
                for tau in a.taus:
                    last = max(1, math.ceil(tau*1000/a.map_ms)) - 1
                    upto = (n_w.squeeze(1).long() - 1).clamp(max=last)
                    prefix[tau][chunk] = torch.softmax(cum[torch.arange(len(chunk)), upto]/(upto + 1).double()[:, None], -1).cpu().numpy()
            outs.append((law, prefix))
    info = dict(parameters=params, fitting_sequences=len(items), steps=steps, s_per_step=float(np.mean(step_times)) if step_times else None,
                peak_gpu_bytes=(torch.cuda.max_memory_allocated() if dev.type == 'cuda' else 0))
    del net, opt
    return outs, info

def device(a):
    import torch
    dev = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    if dev.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_cap_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    return dev
