"""Keyword FSCIL (NeuroBench few-shot class-incremental keyword spotting): the event cochlea front end, the race-level
network, base training with dormant class keys on virtual words, and the class keys of the incremental sessions.

Base training: 100 keyword classes of five languages, 500 clips each. Each batch of 64 clips gets 16 virtual words appended:
the first 35-65% of a word of class a joined to the last 35-65% of a word of class b, the ordered pair (a, b) fixed for each of
100 dormant class keys, which race with the 100 base class keys in one cosine class race on the centred clip embedding. The
dormant keys are dropped after base training. Sessions: each new keyword class gets the class key P mu and bias -mu P mu / 2
from the mean mu of its five example embeddings (centred on the base training mean and normalized), P the inverse of the
shared within-class covariance of the base training embeddings shrunk towards a scaled identity (0.1); the network and every
earlier class key stay unchanged.
"""
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path(os.environ.get('KEYWORD_DATA', Path(__file__).resolve().parents[3]/'data/keyword_fscil'))
CACHE = DATA/'cache_dev'
EVAL = DATA/'cache_eval'
ARMS = {'keyword': dict(d=128, levels=4, dormant=60, head='cosine')}
SHRINK = 0.1

class RaceLevel(nn.Module):
    """Each head races the window itself and every earlier window up to max_lag back: rate exp(q.k / sqrt(dh) +
    clock[head, lag]); the normalized rates weight the delivered values. A k-winner refiner follows (the top k_frac of its units
    fire)."""

    def __init__(self, d, heads, max_lag, k_frac, dropout):
        super().__init__()
        self.heads, self.max_lag = heads, max_lag
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.clock = nn.Parameter(torch.zeros(heads, max_lag + 1))
        self.up, self.down = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.k = max(1, int(round(2 * d * k_frac)))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        B, T, D = h.shape
        heads = self.heads
        dh = D // heads
        q, k, v = self.qkv(self.n1(h)).view(B, T, 3, heads, dh).permute(2, 0, 3, 1, 4)
        lag = torch.arange(T, device=h.device)[:, None] - torch.arange(T, device=h.device)[None, :]
        bias = self.clock[:, lag.clamp(0, self.max_lag)].masked_fill(lag < 0, float('-inf'))
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
        h = h + self.drop(self.out(att.transpose(1, 2).reshape(B, T, D)))
        u = torch.relu(self.up(self.n2(h)))
        if self.k < u.shape[-1]:
            u = u * (u >= u.topk(self.k, dim=-1).values[..., -1:])
        return h + self.drop(self.down(u))

LANGS = ('en', 'fr', 'ca', 'de', 'rw')

FLOOR_DB, STEP_DB = 60.0, 3.0

def load_cache():
    feats = np.load(CACHE / 'logmel64_dev.npy', mmap_mode='r')
    rows = list(csv.DictReader(open(CACHE / 'index_dev.csv', encoding='utf-8')))
    split = np.array([r['split'] for r in rows])
    assert set(split) <= {'train', 'val'}, 'the development cache holds base_train and base_val only'
    label = np.array([int(r['label']) for r in rows])
    lang = np.array([r['lang'] for r in rows])
    assert (label < 100).all() and all(LANGS[c // 20] == L for c, L in zip(label, lang))
    pos = np.full(len(rows), -1)
    seen = {}
    for i in np.where(split == 'train')[0]:
        pos[i] = seen.get(label[i], 0)
        seen[label[i]] = pos[i] + 1
    return feats, split, label, lang, pos

class Front:
    """dB log-mel [B, T, 64] -> window maps [B, T, 3, 64] (level, sqrt ON, sqrt OFF), valid windows, event counts."""

    def __init__(self, dev):
        self.dev = dev
        self.mu = torch.zeros(3, device=dev)
        self.sd = torch.ones(3, device=dev)

    @staticmethod
    def channels(L):
        M = L.amax(dim=(1, 2), keepdim=True)
        r = (L - M + FLOOR_DB).clamp(0.0, FLOOR_DB)
        q = torch.floor(r / STEP_DB)
        dq = q - torch.cat([torch.zeros_like(q[:, :1]), q[:, :-1]], 1)
        on, off = dq.clamp(min=0), (-dq).clamp(min=0)
        act = (r > 0).any(-1) | (on + off > 0).any(-1)
        T = L.shape[1]
        w = torch.arange(T, device=L.device)
        n_valid = torch.where(act, w[None] + 1, torch.zeros_like(act, dtype=torch.long)).amax(1).clamp_min(1)
        return r / FLOOR_DB, on, off, n_valid

    def maps(self, L, standardise=True):
        level, on, off, n_valid = self.channels(L)
        x = torch.stack([level, on.sqrt(), off.sqrt()], 2)
        Wb = int(n_valid.max())
        x = x[:, :Wb]
        valid = torch.arange(Wb, device=x.device)[None] < n_valid[:, None]
        if standardise:
            x = (x - self.mu.view(1, 1, -1, 1)) / self.sd.view(1, 1, -1, 1)
        return x * valid[..., None, None], valid, n_valid, dict(on=on, off=off, level=level)

    @torch.no_grad()
    def fit_stats(self, feats, idx, chunk=1024):
        s1 = torch.zeros(3, dtype=torch.float64, device=self.dev)
        s2 = torch.zeros_like(s1)
        cnt = 0
        for part in np.array_split(idx, max(1, math.ceil(len(idx) / chunk))):
            L = torch.from_numpy(np.asarray(feats[np.sort(part)], dtype=np.float32)).to(self.dev)
            x, valid, _, _ = self.maps(L, standardise=False)
            xv = x[valid].double()
            s1 += xv.sum((0, 2))
            s2 += (xv * xv).sum((0, 2))
            cnt += xv.shape[0] * xv.shape[2]
        self.mu = (s1 / cnt).float()
        self.sd = ((s2 / cnt - (s1 / cnt) ** 2).clamp_min(0).sqrt() + 1e-3).float()

def augment(L, gen, masks=True, params=None):
    """Time stretch (x0.9-1.1) and shift (+-10 frames), band shift (+-3 bands), bilinear in dB with -100 dB outside;
    optional SpecAugment masks (two time masks up to 10 frames, two band masks up to 8 bands). params = (rate, shift, band shift)
    fixes the geometry."""
    B, T, Fb = L.shape
    dev = L.device
    if params is None:
        u = torch.rand(B, 3, generator=gen, device=dev)
        rate, shift, bshift = 0.9 + 0.2 * u[:, 0], -10 + 20 * u[:, 1], -3 + 6 * u[:, 2]
    else:
        rate, shift, bshift = params
    t = torch.arange(T, device=dev, dtype=torch.float32)
    f = torch.arange(Fb, device=dev, dtype=torch.float32)
    c = (T - 1) / 2
    ts = (t[None] - c) * rate[:, None] + c + shift[:, None]
    fs = f[None] + bshift[:, None]
    gy = (2 * ts / (T - 1) - 1)[:, :, None].expand(B, T, Fb)
    gx = (2 * fs / (Fb - 1) - 1)[:, None, :].expand(B, T, Fb)
    grid = torch.stack([gx, gy], -1)
    out = F.grid_sample((L + 100.0)[:, None], grid, mode='bilinear', padding_mode='zeros', align_corners=True)[:, 0] - 100.0
    if masks:
        for _ in range(2):
            w = (torch.rand(B, generator=gen, device=dev) * 11).long()
            s = (torch.rand(B, generator=gen, device=dev) * (T - w).clamp_min(1)).long()
            m = (t[None] >= s[:, None]) & (t[None] < (s + w)[:, None])
            out = torch.where(m[:, :, None], torch.full_like(out, -100.0), out)
            w = (torch.rand(B, generator=gen, device=dev) * 9).long()
            s = (torch.rand(B, generator=gen, device=dev) * (Fb - w).clamp_min(1)).long()
            m = (f[None] >= s[:, None]) & (f[None] < (s + w)[:, None])
            out = torch.where(m[:, None, :], torch.full_like(out, -100.0), out)
    return out

def valid_frames(L):
    """Frames up to the last one with any band above the clip's -60 dB floor (raw dB [B, T, F])."""
    M = L.amax(dim=(1, 2), keepdim=True)
    act = (L - M + FLOOR_DB > 0).any(-1)
    T = L.shape[1]
    w = torch.arange(T, device=L.device)
    return torch.where(act, w[None] + 1, torch.zeros_like(act, dtype=torch.long)).amax(1).clamp_min(1)

def splice(La, Lb, gen):
    """Virtual words: the first 35-65% of each clip of La joined to the last 35-65% of the matching clip of Lb, -100 dB
    after; returns the joined clips and the cut points (a's cut, b's cut, b's valid frames) per clip."""
    B, T, Fb = La.shape
    na, nb = valid_frames(La), valid_frames(Lb)
    u = 0.35 + 0.30 * torch.rand(B, 2, generator=gen, device=La.device)
    ca = (u[:, 0] * na).round().long().clamp(1, T - 1)
    cb = (u[:, 1] * nb).round().long().clamp(0, T - 1)
    t = torch.arange(T, device=La.device)[None]
    from_a = t < ca[:, None]
    ib = t - ca[:, None] + cb[:, None]
    from_b = (~from_a) & (ib < nb[:, None])
    ga = torch.gather(La, 1, t.clamp(max=T - 1).expand(B, T)[..., None].expand(B, T, Fb))
    gb = torch.gather(Lb, 1, ib.clamp(0, T - 1)[..., None].expand(B, T, Fb))
    out = torch.where(from_a[..., None], ga, torch.where(from_b[..., None], gb, torch.full_like(La, -100.0)))
    cuts = list(zip(ca.tolist(), cb.tolist(), nb.tolist()))
    return out, cuts

class TemporalFSCIL(nn.Module):
    """Event-cochlea maps -> a frequency-equivariant window encoder -> race levels over the windows -> the clip
    embedding e (the mean of the valid windows' normalized states) -> the cosine class race on e - c, rate exp(scale cos(e - c, k));
    c is a running mean of the training embeddings (momentum 0.01), the centre that the session readout subtracts."""

    def __init__(self, cin, nb, d, levels, heads, enc, positions, max_lag, k_frac, dropout, n_out, head='window', scale=16.0):
        super().__init__()
        assert nb % 4 == 0 and (nb // 4) % positions == 0
        self.conv = nn.Sequential(nn.Conv1d(cin, enc, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(enc, enc, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                                  nn.Conv1d(enc, enc, 5, padding=2), nn.ReLU())
        self.coarse = nn.Sequential(nn.AdaptiveAvgPool1d(positions), nn.Flatten(), nn.Dropout(dropout), nn.Linear(enc * positions, d))
        self.levels = nn.ModuleList([RaceLevel(d, heads, max_lag, k_frac, dropout) for _ in range(levels)])
        self.norm = nn.LayerNorm(d)
        self.head_kind, self.scale = head, scale
        self.keys = nn.Parameter(torch.randn(n_out, d) / math.sqrt(d))
        self.register_buffer('center', torch.zeros(d))

    def clip_logits(self, maps, valid):
        """The clip's cosine class race; a training-mode call first moves the centre."""
        e = self.embed(maps, valid)
        if self.training:
            with torch.no_grad():
                self.center.mul_(0.99).add_(0.01 * e.detach().mean(0))
        return self.scale * F.normalize(e - self.center, dim=-1) @ F.normalize(self.keys, dim=-1).T

    def states(self, maps):
        B, W = maps.shape[:2]
        h = self.coarse(self.conv(maps.flatten(0, 1))).view(B, W, -1)
        for level in self.levels:
            h = level(h)
        return self.norm(h)


    def embed(self, maps, valid):
        s = self.states(maps)
        return (s * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)

def member_args(arm, n_base):
    c = ARMS[arm]
    return dict(cin=3, nb=64, d=c['d'], levels=c['levels'], heads=4, enc=32, positions=4, max_lag=100, k_frac=0.25,
                dropout=0.1, n_out=n_base + c['dormant'], head=c['head'])

def work_per_clip(windows, d, levels, n_classes, nb=64, cin=3, enc=32, positions=4, k_frac=0.25):
    """Dense multiply-adds of one clip: encoder, race levels, races over earlier windows, and the class race on the
    embedding (n_classes keys, once per clip)."""
    per_window_enc = nb * cin * enc * 5 + (nb // 2) * enc * enc * 5 + (nb // 4) * enc * enc * 5 + enc * positions * d
    k = max(1, int(round(2 * d * k_frac)))
    per_window_level = 4 * d * d + d * 2 * d + k * d
    race = levels * d * windows * (windows + 1)
    return int(windows * (per_window_enc + levels * per_window_level) + race + d * n_classes)

def train_member(a, net, front, feats, label_of, idx, n_base, dormant_pairs, dev, log_every=1):
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    spe = math.ceil(len(idx) / a.batch)
    total = a.epochs * spe
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    gen_cpu = torch.Generator().manual_seed(a.seed * 1000 + 7)
    gen_dev = torch.Generator(device=dev)
    gen_dev.manual_seed(a.seed * 1000 + 11)
    feats_t = None
    if len(idx) * feats.shape[1] * feats.shape[2] * 2 < 2 * 2**30:
        feats_t = torch.from_numpy(np.asarray(feats[np.sort(idx)], dtype=np.float16)).to(dev)
        where = {int(i): j for j, i in enumerate(np.sort(idx))}
    by_class = {}
    for i in idx:
        by_class.setdefault(int(label_of[i]), []).append(int(i))
    n_v = int(round(a.virtual_frac * a.batch)) if dormant_pairs is not None else 0
    log, step = [], 0
    for epoch in range(a.epochs):
        net.train()
        te, tot, tc, tn = time.time(), 0.0, 0, 0
        order = idx[torch.randperm(len(idx), generator=gen_cpu).numpy()]
        for j in range(0, len(order), a.batch):
            b = order[j:j + a.batch]
            if feats_t is not None:
                L = feats_t[torch.tensor([where[int(i)] for i in b], device=dev)].float()
            else:
                L = torch.from_numpy(np.asarray(feats[np.sort(b)], dtype=np.float32)).to(dev)
                b = np.sort(b)
            y = torch.from_numpy(label_of[b]).to(dev)
            if n_v and len(b) == a.batch:
                vj = torch.randint(len(dormant_pairs), (n_v,), generator=gen_cpu).numpy()
                ca_, cb_ = [dormant_pairs[k][0] for k in vj], [dormant_pairs[k][1] for k in vj]
                ia = [by_class[c][int(torch.randint(len(by_class[c]), (1,), generator=gen_cpu))] for c in ca_]
                ib = [by_class[c][int(torch.randint(len(by_class[c]), (1,), generator=gen_cpu))] for c in cb_]
                if feats_t is not None:
                    La = feats_t[torch.tensor([where[i] for i in ia], device=dev)].float()
                    Lb = feats_t[torch.tensor([where[i] for i in ib], device=dev)].float()
                else:
                    La = torch.from_numpy(np.stack([np.asarray(feats[i], dtype=np.float32) for i in ia])).to(dev)
                    Lb = torch.from_numpy(np.stack([np.asarray(feats[i], dtype=np.float32) for i in ib])).to(dev)
                Lv, _ = splice(La, Lb, gen_dev)
                L = torch.cat([L, Lv], 0)
                y = torch.cat([y, torch.from_numpy(n_base + vj).to(dev)], 0)
            L = augment(L, gen_dev, masks=True)
            x, valid, n_valid, _ = front.maps(L)
            clip = net.clip_logits(x, valid)
            loss = F.cross_entropy(clip, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tot += float(loss.detach()) * len(b)
            with torch.no_grad():
                tc += int((clip.detach().argmax(1) == y).sum())
            tn += len(b)
            if a.max_steps and step >= a.max_steps:
                break
        row = dict(epoch=epoch + 1, loss=tot / tn, train_acc=tc / tn, sec=time.time() - te, s_per_step=(time.time() - te) / max(1, math.ceil(tn / a.batch)),
                   lr=sched.get_last_lr()[0])
        log.append(row)
        if (epoch + 1) % log_every == 0 or epoch + 1 == a.epochs:
            print(json.dumps(row), flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    return log, step

@torch.no_grad()
def embed_set(net, front, feats, idx, dev, aug_gen=None, bs=512):
    net.eval()
    out, nw, ev = [], [], []
    for part in np.array_split(np.asarray(idx), max(1, math.ceil(len(idx) / bs))):
        L = torch.from_numpy(np.asarray(feats[part], dtype=np.float32)).to(dev)
        if aug_gen is not None:
            L = augment(L, aug_gen, masks=False)
        x, valid, n_valid, raw = front.maps(L)
        out.append(net.embed(x, valid).float())
        nw.append(n_valid)
        ev.append(torch.stack([(raw['on'] + raw['off']).sum((1, 2)), (raw['level'] > 0).float().sum((1, 2))], 1))
    return torch.cat(out), torch.cat(nw), torch.cat(ev)

class Readout:
    """The class keys of the sessions: embeddings centred on the base training mean and normalized; key P mu and bias
    -mu P mu / 2 with P the inverse of the shrunk shared within-class covariance of the base training embeddings. Scores are
    e.key + bias over the classes seen."""

    def __init__(self, Etr, ytr, base_cls):
        self.m = Etr.mean(0)
        X = self.tf(Etr)
        self.mu = {c: X[ytr == c].mean(0) for c in base_cls}
        R = X - torch.stack([self.mu[int(c)] for c in ytr.tolist()])
        S = (R.T.double() @ R.double()) / len(R)
        D = S.shape[0]
        S = (1 - SHRINK) * S + SHRINK * torch.trace(S) / D * torch.eye(D, dtype=S.dtype, device=S.device)
        ev, V = torch.linalg.eigh(S)
        self.P = (V @ torch.diag(1.0 / ev) @ V.T).float()
        self.keys, self.bias = {}, {}
        for c in base_cls:
            self.set_class(c, self.mu[c])

    def tf(self, E):
        Z = E - self.m
        return Z / Z.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def set_class(self, c, mu):
        self.mu[c] = mu
        k = self.P @ mu
        self.keys[c], self.bias[c] = k, -0.5 * (mu @ k)

    def scores(self, E, classes):
        X = self.tf(E)
        K = torch.stack([self.keys[c] for c in classes], 1)
        b = torch.stack([self.bias[c] for c in classes])
        return X @ K + b

def setup_device(a):
    if torch.cuda.is_available() and not a.cpu:
        dev = torch.device('cuda')
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        dev = torch.device('cpu')
        torch.set_num_threads(a.threads)
    return dev

INC_LANGS = ('fa', 'eo', 'pt', 'eu', 'pl', 'cy', 'nl', 'ru', 'es', 'it')

N_DORMANT = 100

class OutMask:
    def __init__(self, mask):
        self.mask = mask

    def __call__(self, spikes):
        return spikes - self.mask

def softmax(spikes):
    return F.softmax(spikes, dim=-1)

def out2pred(spikes):
    return torch.argmax(spikes, dim=-1)

def squeeze_out(spikes):
    return torch.squeeze(spikes)

def class_mask(seen, dev, n=200):
    m = torch.full((n,), float('inf'), device=dev)
    m[torch.as_tensor(seen, device=dev, dtype=torch.long)] = 0
    return m

class KWinner(nn.Module):
    """The race level's refiner activation as a module (so the harness can count its zeros): ReLU, then only the top k fire."""

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, z):
        u = torch.relu(z)
        if self.k < u.shape[-1]:
            u = u * (u >= u.topk(self.k, dim=-1).values[..., -1:])
        return u

class RaceLevelNB(nn.Module):
    """A trained RaceLevel with the same arithmetic and the refiner's activation as a KWinner module."""

    def __init__(self, level):
        super().__init__()
        self.heads, self.max_lag = level.heads, level.max_lag
        self.n1, self.n2, self.qkv, self.out, self.clock = level.n1, level.n2, level.qkv, level.out, level.clock
        self.up, self.down, self.drop = level.up, level.down, level.drop
        self.kwin = KWinner(level.k)

    def forward(self, h):
        B, T, Dm = h.shape
        heads = self.heads
        dh = Dm // heads
        q, k, v = self.qkv(self.n1(h)).view(B, T, 3, heads, dh).permute(2, 0, 3, 1, 4)
        lag = torch.arange(T, device=h.device)[:, None] - torch.arange(T, device=h.device)[None, :]
        bias = self.clock[:, lag.clamp(0, self.max_lag)].masked_fill(lag < 0, float('-inf'))
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0))
        h = h + self.drop(self.out(att.transpose(1, 2).reshape(B, T, Dm)))
        return h + self.drop(self.down(self.kwin(self.up(self.n2(h)))))

class KeywordEval(nn.Module):
    """dB log-mel [B, 101, 64] -> 200 class scores: event cochlea maps, the trained network's embedding, centring and
    normalization, the keyed readout."""

    def __init__(self, net, front_mu, front_sd, centre, P, n_classes=200):
        super().__init__()
        self.conv, self.coarse, self.norm = net.conv, net.coarse, net.norm
        self.levels = nn.ModuleList([RaceLevelNB(l) for l in net.levels])
        self.register_buffer('front_mu', front_mu.clone())
        self.register_buffer('front_sd', front_sd.clone())
        self.register_buffer('centre', centre.clone())
        self.register_buffer('P', P.clone())
        self.readout = nn.Linear(centre.numel(), n_classes)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.eval()

    def maps(self, L):
        level, on, off, n_valid = Front.channels(L)
        x = torch.stack([level, on.sqrt(), off.sqrt()], 2)
        Wb = int(n_valid.max())
        x = x[:, :Wb]
        valid = torch.arange(Wb, device=x.device)[None] < n_valid[:, None]
        x = (x - self.front_mu.view(1, 1, -1, 1)) / self.front_sd.view(1, 1, -1, 1)
        return x * valid[..., None, None], valid, n_valid

    def embed(self, L):
        x, valid, _ = self.maps(L)
        B, W = x.shape[:2]
        h = self.coarse(self.conv(x.flatten(0, 1))).view(B, W, -1)
        for level in self.levels:
            h = level(h)
        s = self.norm(h)
        return (s * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)

    def cl2n(self, e):
        z = e - self.centre
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def forward(self, L):
        return self.readout(self.cl2n(self.embed(L)))

    @torch.no_grad()
    def set_class(self, c, mu):
        k = self.P @ mu
        self.readout.weight[c] = k
        self.readout.bias[c] = -0.5 * (mu @ k)

def race_macs(n_windows, d, levels):
    return int(levels * d * n_windows * (n_windows + 1))

def official_sessions(seed, lang_classes, pos_of):
    """NeuroBench's IncrementalFewShot draw with an explicit seed: a random order of the ten languages (one per
    session); within each, its 10 classes; 5 shots per class from positions 0-99 of the class's 200-row block (evaluation.csv order);
    queries = positions 100-199. lang_classes: {lang: [10 labels]}; pos_of: {label: row indices ordered by position}."""
    rng = np.random.default_rng(37_100 + seed)
    order = [INC_LANGS[i] for i in rng.permutation(len(INC_LANGS))]
    sessions = []
    for L in order:
        classes = [int(c) for c in rng.permutation(sorted(lang_classes[L]))]
        shots = {c: np.sort(rng.choice(pos_of[c][:100], 5, replace=False)) for c in classes}
        queries = {c: pos_of[c][100:200] for c in classes}
        sessions.append(dict(lang=L, classes=classes, shots=shots, queries=queries))
    return sessions

def load_eval():
    feats = np.load(EVAL / 'logmel64_eval.npy', mmap_mode='r')
    rows = list(csv.DictReader(open(EVAL / 'index_eval.csv', encoding='utf-8')))
    split = np.array([r['split'] for r in rows])
    label = np.array([int(r['label']) for r in rows])
    lang = np.array([r['lang'] for r in rows])
    pos = np.array([int(r['position']) for r in rows])
    return feats, split, label, lang, pos
