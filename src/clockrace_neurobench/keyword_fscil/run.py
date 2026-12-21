"""Keyword FSCIL: fetch and decode the data, base training, and the official evaluation through NeuroBench's Benchmark.

    python -m clockrace_neurobench.keyword_fscil.run --stage fetch
    python -m clockrace_neurobench.keyword_fscil.run --stage cache --which dev       (base_train and base_val: 60,000 clips)
    python -m clockrace_neurobench.keyword_fscil.run --stage cache --which eval      (base_test and the ten new languages)
    python -m clockrace_neurobench.keyword_fscil.run --stage fit --seed 0 --tag kw_s0
    python -m clockrace_neurobench.keyword_fscil.run --stage evaluate --seed 0 --tag kw_s0
    python -m clockrace_neurobench.keyword_fscil.run --stage summary --parts kw_s0,kw_s1,kw_s2 --tag kw

fit trains on the base classes' training clips only and saves the network. evaluate builds the session class keys from the
base training embeddings and the five example clips of each new class, then runs the eleven sessions: session 0 through
Benchmark at batch size 1 with the full metric list (footprint, connection sparsity, accuracy, activation sparsity, synaptic
operations), sessions 1-10 through Benchmark for accuracy, with NeuroBench's own post-processors (mask to the classes seen,
softmax, argmax). Seed s also seeds the session draw (language order and shots). --until dev-check stops after the check on
development material (base_val), before any evaluation clip is read.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import audio as A
from . import member as M

RESULTS = Path(os.environ.get('KEYWORD_RESULTS', Path(__file__).resolve().parents[3]/'results/keyword_fscil'))
SECONDARY_DRAWS = 100


def prepare(a):
    """The device, the seeds, the development cache, the network and the dormant keys' ordered pairs, as the fit draws them."""
    dev = M.setup_device(a)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    feats, split, label, lang, pos = M.load_cache()
    base_cls = list(range(100))
    train_idx = np.where(split == 'train')[0]
    assert len(train_idx) == 50000
    front = M.Front(dev)
    margs = dict(M.member_args('keyword', 100), n_out=100 + M.N_DORMANT)
    net = M.TemporalFSCIL(**margs).to(dev)
    rng = np.random.default_rng(5_000 + a.seed)
    cand = [(i, j) for i in range(100) for j in range(100) if i != j]
    pairs = [cand[k] for k in rng.choice(len(cand), M.N_DORMANT, replace=False)]
    return dev, feats, split, label, base_cls, train_idx, front, margs, net, pairs


def stage_fit(a):
    ck = RESULTS/f'{a.tag}.pt'
    if ck.exists():
        raise SystemExit(f'{ck} exists; choose a new tag')
    RESULTS.mkdir(parents=True, exist_ok=True)
    dev, feats, split, label, base_cls, train_idx, front, margs, net, pairs = prepare(a)
    front.fit_stats(feats, train_idx)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    tf = time.time()
    log, steps = M.train_member(a, net, front, feats, label, train_idx, 100, pairs, dev)
    fit_min = (time.time() - tf)/60
    torch.save(dict(state=net.state_dict(), member=margs, front_mu=front.mu.cpu(), front_sd=front.sd.cpu(), pairs=[list(p) for p in pairs],
                    log=log, steps=steps, fit_minutes=fit_min, complete=True, args=vars(a)), ck)
    print(json.dumps(dict(fit=a.tag, steps=steps, minutes=fit_min)), flush=True)


def stage_evaluate(a):
    from neurobench.benchmarks import Benchmark
    from neurobench.metrics.static import ConnectionSparsity, Footprint
    from neurobench.metrics.workload import ActivationSparsity, ClassificationAccuracy, SynapticOperations
    from neurobench.models import TorchModel
    t0 = time.time()
    dev, feats, split, label, base_cls, train_idx, front, margs, net, pairs = prepare(a)
    c = torch.load(RESULTS/f'{a.tag}.pt', map_location='cpu', weights_only=False)
    assert c['complete'] and c['pairs'] == [list(p) for p in pairs]
    net.load_state_dict(c['state'])
    front.mu, front.sd = c['front_mu'].to(dev), c['front_sd'].to(dev)
    net.eval()
    n_params = int(sum(p.numel() for p in net.parameters()))
    Etr = M.embed_set(net, front, feats, train_idx, dev)[0]
    ytr = torch.from_numpy(label[train_idx]).to(dev)
    ro = M.Readout(Etr, ytr, base_cls)
    val_idx = np.where(split == 'val')[0]
    Ev = M.embed_set(net, front, feats, val_idx, dev)[0]
    yv = label[val_idx]
    with torch.no_grad():
        trained = []
        for j in range(0, 2048, 256):
            L = torch.from_numpy(np.asarray(feats[val_idx[j:j + 256]], dtype=np.float32)).to(dev)
            x, valid, _, _ = front.maps(L)
            trained.append(net.clip_logits(x, valid)[:, :100].argmax(1).cpu().numpy())
        trained = np.concatenate(trained)
    pre = dict(trained_race_on_2048_base_val=float((trained == yv[:2048]).mean()),
               session0_keys_on_base_val=float((ro.scores(Ev, base_cls).argmax(1).cpu().numpy() == yv).mean()))
    print(json.dumps(dict(dev_check=pre)), flush=True)
    if a.until == 'dev-check':
        (RESULTS/f'{a.tag}.dev_check.json').write_text(json.dumps(dict(tag=a.tag, seed=a.seed, parameters=n_params, dev_check=pre), indent=1) + '\n')
        return
    sfeats, sspl, slab, slang, spos = M.load_eval()
    test_idx = np.where(sspl == 'base_test')[0]
    ev_rows = np.where(sspl == 'evaluation')[0]
    lang_classes = {L: sorted(set(slab[ev_rows][slang[ev_rows] == L].tolist())) for L in M.INC_LANGS}
    pos_of = {}
    for c_ in range(100, 200):
        r_ = ev_rows[slab[ev_rows] == c_]
        pos_of[c_] = r_[np.argsort(spos[r_])]
    sessions = M.official_sessions(a.seed, lang_classes, pos_of)
    mod = M.KeywordEval(net, front.mu, front.sd, ro.m, ro.P, n_classes=200).to(dev)
    for c_ in base_cls:
        mod.set_class(c_, ro.mu[c_])
    Ltest = torch.from_numpy(np.asarray(sfeats[test_idx], dtype=np.float32))
    ytest = torch.from_numpy(slab[test_idx])
    model = TorchModel(mod)
    model.add_activation_module(M.KWinner)
    t1 = time.time()
    loader1 = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Ltest, ytest), batch_size=1)
    bench = Benchmark(model, metric_list=[[Footprint, ConnectionSparsity], [ClassificationAccuracy, ActivationSparsity, SynapticOperations]],
                      dataloader=loader1, preprocessors=[], postprocessors=[])
    res0 = bench.run(quiet=True, device=str(dev), postprocessors=[M.OutMask(M.class_mask(base_cls, dev)), M.softmax, M.out2pred])
    model.cleanup_hooks()
    resource_min = (time.time() - t1)/60
    with torch.no_grad():
        nw = np.array([int(mod.maps(Ltest[i:i + 1].to(dev))[2]) for i in range(len(test_idx))])
    race = float(np.mean([M.race_macs(int(w), mod.centre.numel(), len(mod.levels)) for w in nw]))
    with torch.no_grad():
        Etest = torch.cat([mod.embed(Ltest[i:i + 256].to(dev)) for i in range(0, len(test_idx), 256)])
        Lev = torch.from_numpy(np.asarray(sfeats[ev_rows], dtype=np.float32))
        Eev = torch.cat([mod.embed(Lev[i:i + 256].to(dev)) for i in range(0, len(ev_rows), 256)])
    ev_pos = {int(r): j for j, r in enumerate(ev_rows)}
    curve, seen = [], list(base_cls)
    for s in range(len(sessions) + 1):
        if s > 0:
            S = sessions[s - 1]
            for c_ in S['classes']:
                e5 = Eev[[ev_pos[int(r)] for r in S['shots'][c_]]]
                mod.set_class(c_, mod.cl2n(e5).mean(0))
            seen += S['classes']
        q_rows = np.concatenate([sessions[j]['queries'][c_] for j in range(s) for c_ in sessions[j]['classes']]) if s else np.array([], dtype=int)
        Lq = torch.cat([Ltest, torch.from_numpy(np.asarray(sfeats[q_rows], dtype=np.float32))]) if s else Ltest
        yq = torch.cat([ytest, torch.from_numpy(slab[q_rows])]) if s else ytest
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Lq, yq), batch_size=256)
        bench = Benchmark(TorchModel(mod), metric_list=[[], [ClassificationAccuracy]], dataloader=loader, preprocessors=[], postprocessors=[])
        res = bench.run(quiet=True, device=str(dev), postprocessors=[M.OutMask(M.class_mask(seen, dev)), M.softmax, M.out2pred, M.squeeze_out])
        with torch.no_grad():
            Eq = torch.cat([Etest, Eev[[ev_pos[int(r)] for r in q_rows]]]) if s else Etest
            logits = mod.readout(mod.cl2n(Eq)) - M.class_mask(seen, dev)
            pred = logits.argmax(1).cpu().numpy()
        yqn = yq.numpy()
        corr = pred == yqn
        nb_ = len(test_idx)
        row = dict(session=s, language=None if s == 0 else sessions[s - 1]['lang'], classes=len(seen), n=int(len(yqn)),
                   acc=float(res['ClassificationAccuracy']), acc_from_embeddings=float(corr.mean()), base_acc=float(corr[:nb_].mean()),
                   novel_acc=None if s == 0 else float(corr[nb_:].mean()),
                   new_acc=None if s == 0 else float(corr[np.isin(yqn, sessions[s - 1]['classes'])].mean()))
        curve.append(row)
        print(json.dumps(row), flush=True)
    sa = float(np.mean([r['acc'] for r in curve]))*100
    per_lang = {}
    with torch.no_grad():
        q_all = np.concatenate([S['queries'][c_] for S in sessions for c_ in S['classes']])
        Eq = Eev[[ev_pos[int(r)] for r in q_all]]
        pred = (mod.readout(mod.cl2n(Eq)) - M.class_mask(seen, dev)).argmax(1).cpu().numpy()
    yq_all = slab[q_all]
    for S in sessions:
        m_ = np.isin(yq_all, S['classes'])
        per_lang[S['lang']] = float((pred[m_] == yq_all[m_]).mean())
    sec = []
    for r in range(SECONDARY_DRAWS):
        ses = M.official_sessions(1000*(a.seed + 1) + r, lang_classes, pos_of)
        keys = {c_: (ro.keys[c_], ro.bias[c_]) for c_ in base_cls}
        seen2, accs = list(base_cls), []
        Xt = mod.cl2n(Etest)
        for s in range(11):
            if s > 0:
                for c_ in ses[s - 1]['classes']:
                    mu = mod.cl2n(Eev[[ev_pos[int(x)] for x in ses[s - 1]['shots'][c_]]]).mean(0)
                    k = ro.P @ mu
                    keys[c_] = (k, -0.5*(mu @ k))
                seen2 += ses[s - 1]['classes']
            q = np.concatenate([ses[j]['queries'][c_] for j in range(s) for c_ in ses[j]['classes']]) if s else np.array([], dtype=int)
            X = torch.cat([Xt, mod.cl2n(Eev[[ev_pos[int(x)] for x in q]])]) if s else Xt
            y = np.concatenate([slab[test_idx], slab[q]]) if s else slab[test_idx]
            K = torch.stack([keys[c_][0] for c_ in seen2], 1)
            b = torch.stack([keys[c_][1] for c_ in seen2])
            p = np.array(seen2)[(X @ K + b).argmax(1).cpu().numpy()]
            accs.append(float((p == y).mean()))
        sec.append(dict(session_average=float(np.mean(accs))*100, final=accs[-1]*100))
    sm = {k: (float(v) if not isinstance(v, dict) else {kk: float(vv) for kk, vv in v.items()}) for k, v in res0.items()}
    rec = dict(tag=a.tag, seed=a.seed, parameters=n_params, dormant_keys=M.N_DORMANT, dev_check=pre,
               sessions_drawn=[dict(lang=S['lang'], classes=S['classes'], shots={str(c_): [int(x) for x in S['shots'][c_]] for c_ in S['classes']})
                               for S in sessions],
               curve=curve, session_average=sa, final=curve[-1]['acc']*100, session0=curve[0]['acc']*100,
               base_fall=(curve[0]['base_acc'] - curve[-1]['base_acc'])*100,
               new_class_mean=float(np.mean([r['new_acc'] for r in curve[1:]]))*100, per_language_final=per_lang,
               harness_session0=sm, race_macs_per_clip=race, windows_per_clip=float(nw.mean()), resource_run_minutes=resource_min,
               secondary=dict(draws=SECONDARY_DRAWS, session_average_mean=float(np.mean([x['session_average'] for x in sec])),
                              session_average_sd=float(np.std([x['session_average'] for x in sec])),
                              final_mean=float(np.mean([x['final'] for x in sec]))),
               harness_equals_embeddings=all(abs(r['acc'] - r['acc_from_embeddings'])*r['n'] <= 1.0 for r in curve),
               wall_minutes=(time.time() - t0)/60, device=str(dev))
    (RESULTS/f'{a.tag}.eval.json').write_text(json.dumps(rec, indent=1, default=float) + '\n')
    print(json.dumps(dict(tag=a.tag, session_average=sa, final=rec['final'], session0=rec['session0'], harness=sm)), flush=True)


def stage_summary(a):
    recs = [json.loads((RESULTS/f'{t}.eval.json').read_text()) for t in a.parts.split(',')]
    sa = np.array([r['session_average'] for r in recs])
    out = dict(parts=a.parts.split(','), session_average_mean=float(sa.mean()), session_average_sd=float(sa.std()),
               session_average_by_seed=sa.tolist(), final_mean=float(np.mean([r['final'] for r in recs])),
               session0_mean=float(np.mean([r['session0'] for r in recs])),
               curve_mean=[float(np.mean([r['curve'][s]['acc'] for r in recs]))*100 for s in range(11)],
               harness_session0_mean={k: (float(np.mean([r['harness_session0'][k] for r in recs])) if not isinstance(recs[0]['harness_session0'][k], dict)
                                          else {kk: float(np.mean([r['harness_session0'][k][kk] for r in recs])) for kk in recs[0]['harness_session0'][k]})
                                      for k in recs[0]['harness_session0']},
               race_macs_per_clip_mean=float(np.mean([r['race_macs_per_clip'] for r in recs])))
    (RESULTS/f'{a.tag}.summary.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(dict(session_average=round(out['session_average_mean'], 2), sd=round(out['session_average_sd'], 2))))


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', required=True, choices=['fetch', 'cache', 'fit', 'evaluate', 'summary'])
    p.add_argument('--which', choices=['dev', 'eval'], default='dev')
    p.add_argument('--tag', default='')
    p.add_argument('--parts', default='')
    p.add_argument('--until', choices=['all', 'dev-check'], default='all')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--weight-decay', type=float, default=5e-2)
    p.add_argument('--virtual-frac', type=float, default=0.25)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--gpu-cap-gib', type=float, default=8.0)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    return p


def main(argv=None):
    a = get_parser().parse_args(argv)
    if a.stage == 'fetch':
        print(A.fetch())
    elif a.stage == 'cache':
        A.build_cache(a.which, a.workers)
    else:
        if not a.tag or Path(a.tag).name != a.tag:
            raise SystemExit('--tag NAME is required (a bare name)')
        dict(fit=stage_fit, evaluate=stage_evaluate, summary=stage_summary)[a.stage](a)


if __name__ == '__main__':
    main()
