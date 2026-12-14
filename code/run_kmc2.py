"""Open-ended small-mutation-limit dynamics by rejection-free kinetic Monte Carlo.
Usage: python code/run_kmc2.py [configs.json] [worker] [n_workers] [outdir]
Config keys: name, K, amax, bmax, eps, bb, kappa, cmode ('bits'|'active'|'table'), N, beta,
u [u_pt,u_add,u_del], reversible (0/1), steps, burn, seed, start [s,p,r]."""
import sys, json, time, os
import numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unthrottle  # noqa: F401  (Windows EcoQoS)
from core2 import pair_stats, nash_check, minimal_arch, neighbours, fix_prob


@njit(cache=True)
def gcost(a, b, r, kappa, cmode):
    if cmode == 0:
        return kappa * (a + b)
    if cmode == 1:
        ma, mb, mr = minimal_arch(a, b, r)
        return kappa * (ma + mb)
    return kappa * (2.0 ** (a + b) - 1.0)


@njit(cache=True)
def rates(a, b, r, pRR, K, amax, bmax, u0, u1, u2, rev, eps, bb, cc, kappa, cmode, N, beta, rule_id, w):
    NA, NB, NR, P = neighbours(a, b, r, K, amax, bmax, u0, u1, u2, rev)
    m = NA.shape[0]
    rt = np.zeros(m); sM = np.zeros(m); cM = np.zeros(m)
    costR = gcost(a, b, r, kappa, cmode)
    for j in range(m):
        if NA[j] == a and NB[j] == b and NR[j] == r:
            continue
        d = max(max(a, b), max(NA[j], NB[j]), 1)
        dm = max(NA[j], NB[j], 1)
        costM = gcost(NA[j], NB[j], NR[j], kappa, cmode)
        pMR, pRM, c1, c2 = pair_stats(d, NA[j], NB[j], NR[j], a, b, r, eps, 1.0, bb, cc, 0)
        pMM, _x, cm, _y = pair_stats(dm, NA[j], NB[j], NR[j], NA[j], NB[j], NR[j], eps, 1.0, bb, cc, 0)
        sM[j] = pMM; cM[j] = cm
        rt[j] = P[j] * fix_prob(pMM - costM, pMR - costM, pRM - costR, pRR - costR, N, beta, rule_id, w)
    return NA, NB, NR, rt, sM, cM


def chain(cfg):
    K = cfg['K']; amax = cfg.get('amax', 3); bmax = cfg.get('bmax', 3)
    eps = cfg['eps']; bb = cfg.get('bb', 5.0); cc = 1.0
    kappa = cfg['kappa']; cmode = {'bits': 0, 'active': 1, 'table': 2}[cfg.get('cmode', 'bits')]
    N = cfg.get('N', 50); beta = cfg.get('beta', 1.0); rule_id = cfg.get('rule_id', 0); w = cfg.get('w', 0.1)
    u = cfg.get('u', [0.8, 0.1, 0.1]); rev = cfg.get('reversible', 0)
    steps = cfg['steps']; burn = int(cfg.get('burn', 0.1) * steps)
    rng = np.random.default_rng(cfg['seed'])
    a, b, r = cfg.get('start', [0, 0, 0]); r = np.uint64(r)
    cache = {}; selfc = {}; nashc = {}; kminc = {}
    d0 = max(a, b, 1)
    p0, _, c0, _ = pair_stats(d0, a, b, r, a, b, r, eps, 1.0, bb, cc, 0)
    selfc[(a, b, int(r))] = (p0, c0)
    S = max(amax, bmax) + 1
    arch_t = np.zeros((S, S)); march_t = np.zeros((S, S))
    tsum = 0.0; csum = 0.0; ksum = 0.0
    nb_ = 20; bt = np.zeros(nb_); bc_ = np.zeros(nb_); bk = np.zeros(nb_)
    n_exit = 0; n_exit_nash = 0; n_enter = 0
    trace = []
    distinct = set()
    t0 = time.time()

    def is_nash(key):
        if key not in nashc:
            g, pi, loss, mg, sc = nash_check(max(key[0], key[1], 1), key[0], key[1], np.uint64(key[2]), eps, bb, cc)
            nashc[key] = bool(loss <= 1e-9)
        return nashc[key]

    for st in range(steps):
        key = (a, b, int(r))
        pRR, cRR = selfc[key]
        ent = cache.get(key)
        if ent is None:
            NA, NB, NR, rt, sM, cM = rates(a, b, r, pRR, K, amax, bmax, u[0], u[1], u[2], rev, eps, bb, cc,
                                           kappa, cmode, N, beta, rule_id, w)
            ent = (NA, NB, NR, np.cumsum(rt), sM, cM)
            if len(cache) > 250000:
                cache.clear()
            cache[key] = ent
        NA, NB, NR, cs, sM, cM = ent
        tot = cs[-1]; hold = 1.0 / tot
        post = st >= burn
        if post:
            if key not in kminc:
                ma, mb, _ = minimal_arch(a, b, r); kminc[key] = (int(ma), int(mb))
            ma, mb = kminc[key]
            tsum += hold; csum += hold * cRR; ksum += hold * (a + b)
            jb = min(nb_ - 1, int((st - burn) * nb_ / (steps - burn)))
            bt[jb] += hold; bc_[jb] += hold * cRR; bk[jb] += hold * (a + b)
            arch_t[a, b] += hold; march_t[ma, mb] += hold
            if len(distinct) < 2000000:
                distinct.add(key)
        j = min(int(np.searchsorted(cs, rng.random() * tot, side='right')), len(cs) - 1)
        na, nb, nr = int(NA[j]), int(NB[j]), NR[j]
        nkey = (na, nb, int(nr))
        if nkey not in selfc:
            if len(selfc) > 1500000:
                selfc = {key: selfc[key]}
            selfc[nkey] = (float(sM[j]), float(cM[j]))
        if post:
            fc = cRR >= 0.5; tc = selfc[nkey][1] >= 0.5
            if fc and not tc:
                n_exit += 1
                n_exit_nash += int(is_nash(key))
            if tc and not fc:
                n_enter += 1
        if st % max(1, steps // 500) == 0:
            trace.append([st, a + b, float(cRR), float(tsum)])
        a, b, r = na, nb, np.uint64(nr)
    return dict(cfg=cfg, coop=csum / tsum, kmean=ksum / tsum,
                kmin=float((march_t * (np.arange(S)[:, None] + np.arange(S)[None, :])).sum() / tsum),
                batch_coop=(bc_ / bt).tolist(), batch_k=(bk / bt).tolist(), batch_t=bt.tolist(),
                arch=(arch_t / tsum).tolist(), march=(march_t / tsum).tolist(),
                n_exit=n_exit, n_exit_nash=n_exit_nash, n_enter=n_enter, n_distinct=len(distinct),
                trace=trace, seconds=time.time() - t0)


if __name__ == '__main__':
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kmc2_configs.json')
    wi = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    outdir = sys.argv[4] if len(sys.argv) > 4 else os.path.join('results', 'kmc')
    with open(cfg_path, encoding='utf8') as fh:
        cfgs = json.load(fh)
    os.makedirs(outdir, exist_ok=True)
    for i, cfg in enumerate(cfgs):
        if i % nw != wi:
            continue
        fn = os.path.join(outdir, cfg['name'] + '.json')
        if os.path.exists(fn):
            continue
        res = chain(cfg)
        with open(fn + '.tmp', 'w', encoding='utf8') as fh:
            json.dump(res, fh)
        os.replace(fn + '.tmp', fn)
        print(cfg['name'], round(res['coop'], 3), round(res['kmean'], 2), round(res['seconds']), flush=True)
