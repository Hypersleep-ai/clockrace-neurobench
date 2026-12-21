"""Keyword FSCIL audio: the NeuroBench MSWC subset at its pinned revision, decoded with ffmpeg's libopus decoder at 48 kHz and
zero-padded to one second as NeuroBench's loader pads, and turned into 64-band log-mel frames (1,024-point periodic Hann STFT,
10 ms hop, 101 frames, 60-8,000 Hz, HTK mel scale, dB floored at -100 dB).
"""
import ast
import csv
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

DATA = Path(os.environ.get('KEYWORD_DATA', Path(__file__).resolve().parents[3]/'data/keyword_fscil'))
ARCHIVE = DATA/'mswc_fscil.tar.gz'
CACHE_DEV = DATA/'cache_dev'
CACHE_EVAL = DATA/'cache_eval'


def keywords_source():
    """NeuroBench's MSWC dataset module, read as text (importing it would need torchaudio)."""
    return Path(importlib.util.find_spec('neurobench').origin).parent/'datasets'/'MSWC_dataset.py'

URL = 'https://huggingface.co/datasets/NeuroBench/mswc_fscil_subset/resolve/0c46e5872b18487ec0800937fca568bca7d175cf/mswc_fscil.tar.gz'

REVISION = '0c46e5872b18487ec0800937fca568bca7d175cf'

ARCHIVE_SHA256 = 'fb3363fd7e98f23b507f38f7059cb566eacfe8c7f4212b024513726d0d984a43'

ARCHIVE_BYTES = 651349274

BASE_LANGS = ('en', 'fr', 'ca', 'de', 'rw')

INC_LANGS = ('fa', 'eo', 'pt', 'eu', 'pl', 'cy', 'nl', 'ru', 'es', 'it')

DEV_CSVS = ('MSWC/base_train.csv', 'MSWC/base_val.csv')

SR, NSAMP = 48000, 48000

N_FFT, HOP, N_MELS, F_MIN, F_MAX = 1024, 480, 64, 60.0, 8000.0

FRAMES = 1 + NSAMP // HOP

FFMPEG = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-threads', '1', '-c:a', 'libopus', '-i', 'pipe:0',
          '-ac', '1', '-ar', str(SR), '-f', 'f32le', 'pipe:1']

def fscil_keywords():
    """NeuroBench's official keyword list (label = index), read from the installed package's source by literal
    evaluation."""
    tree = ast.parse(keywords_source().read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'FSCIL_KEYWORDS' for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise SystemExit('FSCIL_KEYWORDS not found in the vendored source')

def mel_fbank():
    """torchaudio.functional.melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm=None, mel_scale='htk'),
    re-implemented: triangles on HTK mel points over the linear FFT bin frequencies. Returns [n_freqs, n_mels]."""
    n_freqs = N_FFT // 2 + 1
    all_freqs = torch.linspace(0, SR // 2, n_freqs, dtype=torch.float64)
    m_min, m_max = 2595.0 * np.log10(1.0 + F_MIN / 700.0), 2595.0 * np.log10(1.0 + F_MAX / 700.0)
    m_pts = torch.linspace(m_min, m_max, N_MELS + 2, dtype=torch.float64)
    f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.minimum(down, up), min=0.0).float()

def logmel(wave, fb, window):
    """wave [B, 48000] float32 -> dB log-mel [B, 101, 64] float32."""
    X = torch.stft(wave, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=window, center=True, pad_mode='reflect',
                   return_complex=True)
    power = X.real ** 2 + X.imag ** 2
    mel = torch.einsum('bft,fm->btm', power, fb)
    return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))

def decode(blob):
    r = subprocess.run(FFMPEG, input=blob, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {r.stderr.decode(errors="replace")[:400]}')
    return np.frombuffer(r.stdout, dtype='<f4').copy()

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch():
    """Download the NeuroBench MSWC FSCIL archive at its pinned revision (651 MB) and check its SHA-256."""
    DATA.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix('.part')
        with urllib.request.urlopen(URL, timeout=600) as r, open(tmp, 'wb') as f:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        tmp.rename(ARCHIVE)
    if sha256(ARCHIVE) != ARCHIVE_SHA256 or ARCHIVE.stat().st_size != ARCHIVE_BYTES:
        raise SystemExit('archive SHA-256 differs from the pinned revision')
    return str(ARCHIVE)


def index_rows(which):
    """The clips of one cache in CSV order. dev: base_train.csv then base_val.csv (the base classes' training and validation
    clips). eval: base_test.csv, then each incremental language's evaluation.csv (in each, 10 classes in contiguous 200-row
    blocks: positions 0-99 are the support pool, 100-199 the queries)."""
    keywords = fscil_keywords()
    want = DEV_CSVS if which == 'dev' else ('MSWC/base_test.csv',) + tuple(f'MSWC/{L}/evaluation.csv' for L in INC_LANGS)
    texts = {}
    with tarfile.open(ARCHIVE, 'r|gz') as t:
        for m in t:
            if m.isfile() and m.name in want:
                texts[m.name] = t.extractfile(m).read().decode('utf-8')
    rows = []
    for name in want:
        rd = csv.reader(io.StringIO(texts[name]))
        assert next(rd) == ['LINK', 'WORD', 'LANGUAGE']
        split = name.split('_')[1].split('.')[0] if which == 'dev' else ('base_test' if name.endswith('base_test.csv') else 'evaluation')
        for link, word, lang in rd:
            rows.append(dict(split=split, member=f'MSWC/{lang}/clips/{link}', word=word, lang=lang, label=keywords.index(word)))
    if which == 'eval':
        pos = {}
        for r in rows:
            if r['split'] == 'evaluation':
                k = (r['lang'], r['label'])
                r['position'] = pos.get(k, 0)
                pos[k] = r['position'] + 1
            else:
                r['position'] = -1
    return rows


def build_cache(which, workers=4):
    """Decode every clip of the cache with ffmpeg's libopus decoder, zero-pad to 48,000 samples and store the float16 log-mel."""
    out = CACHE_DEV if which == 'dev' else CACHE_EVAL
    out.mkdir(parents=True, exist_ok=True)
    if sha256(ARCHIVE) != ARCHIVE_SHA256:
        raise SystemExit('archive SHA-256 differs from the pinned revision')
    torch.set_num_threads(max(1, workers))
    rows = index_rows(which)
    row_of = {r['member']: i for i, r in enumerate(rows)}
    feats = np.zeros((len(rows), FRAMES, N_MELS), dtype=np.float16)
    nsamp = np.zeros(len(rows), dtype=np.int32)
    fb, window = mel_fbank(), torch.hann_window(N_FFT, periodic=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=workers) as pool, tarfile.open(ARCHIVE, 'r|gz') as t:
        pending = []

        def flush(batch):
            nonlocal done
            waves = list(pool.map(decode, [b for _, b in batch]))
            W = np.zeros((len(batch), NSAMP), dtype=np.float32)
            for j, ((i, _), w) in enumerate(zip(batch, waves)):
                nsamp[i] = len(w)
                W[j, :min(len(w), NSAMP)] = w[:NSAMP]
            feats[[i for i, _ in batch]] = logmel(torch.from_numpy(W), fb, window).numpy().astype(np.float16)
            done += len(batch)

        for m in t:
            if m.isfile() and m.name in row_of:
                pending.append((row_of[m.name], t.extractfile(m).read()))
                if len(pending) == 256:
                    flush(pending)
                    pending = []
        if pending:
            flush(pending)
    assert done == len(rows) and nsamp.max() <= NSAMP and nsamp.min() > 0, 'every clip decoded, none longer than 1 s, none empty'
    stem = 'dev' if which == 'dev' else 'eval'
    np.save(out/f'logmel64_{stem}.npy', feats)
    cols = ['row', 'split', 'member', 'word', 'lang', 'label'] + (['position'] if which == 'eval' else [])
    with open(out/f'index_{stem}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(rows):
            w.writerow([i] + [r[c] for c in cols[1:]])
    rec = dict(cache=which, clips=len(rows), archive_sha256=ARCHIVE_SHA256, minutes=round((time.time() - t0)/60, 1),
               files={p.name: sha256(p) for p in (out/f'logmel64_{stem}.npy', out/f'index_{stem}.csv')})
    (out/'cache.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec))
    return rec
