"""Exact small-mutation-limit analyses on the complete universe U3 (s+p<=3; 1,082 genotypes).
Usage: python code/run_u3v2.py TASK [OUTDIR] [arg]
TASK in: coop (arg = eps index; writes cooperation matrices), main (arg = eps index), univ, fixed,
neutral, flux, robust, modeller, discount."""
import sys, os, json, time
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unthrottle  # noqa: F401  (Windows EcoQoS)
from core2 import enumerate_universe, minimal_arch, neighbours, pair_stats, nash_check, gth, fix_prob

EPS = [0.001, 0.01, 0.05, 0.1]
BCS = [2.0, 3.0, 5.0, 8.0]
KAP = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
KAP_R = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
U_BASE = (0.8, 0.1, 0.1)

A, B, R = enumerate_universe(3)
n = len(A); k = A + B
MA = np.zeros(n, np.int64); MB = np.zeros(n, np.int64); MR = np.zeros(n, np.uint64)
for i in range(n):
    MA[i], MB[i], MR[i] = minimal_arch(A[i], B[i], R[i])
kmin = MA + MB
gid = {(int(a), int(b), int(r)): i for i, (a, b, r) in enumerate(zip(A, B, R))}
minid = np.array([gid[(int(MA[i]), int(MB[i]), int(MR[i]))] for i in range(n)])
ALLD = minid == gid[(0, 0, 0)]
WSLS = minid == gid[(1, 1, 9)]
ARCH = [(a, b) for kk in range(4) for a in range(4) for b in range(4) if a + b == kk]


@njit(parallel=True, cache=True)
def coop_matrix(A, B, R, eps, delta, init_mode):
    m = A.shape[0]
    C = np.zeros((m, m))
    for i in prange(m):
        for j in range(i, m):
            d = max(max(A[i], B[i]), max(A[j], B[j]), 1)
            p1, p2, c1, c2 = pair_stats(d, A[i], B[i], R[i], A[j], B[j], R[j], eps, delta, 1.0, 1.0, init_mode)
            C[i, j] = c1; C[j, i] = c2
    return C


@njit(parallel=True, cache=True)
def rho_matrix(P, cost, N, beta, rule_id, w):
    m = P.shape[0]
    rho = np.zeros((m, m))
    for i in prange(m):
        pRR = P[i, i] - cost[i]
        for j in range(m):
            if j != i:
                rho[i, j] = fix_prob(P[j, j] - cost[j], P[j, i] - cost[j], P[i, j] - cost[i], pRR, N, beta, rule_id, w)
    return rho


@njit(parallel=True, cache=True)
def nash_flags(A, B, R, eps, bb):
    m = A.shape[0]
    loss = np.zeros(m); sc = np.zeros(m); scl = np.zeros(m)
    for i in prange(m):
        d = max(A[i], B[i], 1)
        g, pi, ls, mg, c = nash_check(d, A[i], B[i], R[i], eps, bb, 1.0)
        loss[i] = ls; sc[i] = c
        scl[i] = pair_stats(d, A[i], B[i], R[i], A[i], B[i], R[i], 1e-7, 1.0, 1.0, 1.0, 0)[2]
    return loss, sc, scl


def cost_vec(kappa, mode, idx=None):
    kk = k if idx is None else k[idx]
    km = kmin if idx is None else kmin[idx]
    if mode == 'bits':
        return kappa * kk.astype(float)
    if mode == 'active':
        return kappa * km.astype(float)
    if mode == 'table':
        return kappa * (2.0 ** kk - 1.0)
    raise ValueError(mode)


def local_kernel(idx, K, u=U_BASE, rev=0, amax=3, bmax=3):
    loc = {int(g): j for j, g in enumerate(idx)}
    m = len(idx)
    Mu = np.zeros((m, m))
    for j, g in enumerate(idx):
        NA, NB, NR, P = neighbours(A[g], B[g], R[g], K, amax, bmax, u[0], u[1], u[2], rev)
        for a, b, r, p in zip(NA, NB, NR, P):
            t = loc[gid[(int(a), int(b), int(r))]]
            if t != j:
                Mu[j, t] += p
    return Mu


def hamming_kernel(idx):
    """Point mutations only (one entry flipped, uniform over entries) within a fixed architecture."""
    loc = {int(g): j for j, g in enumerate(idx)}
    m = len(idx)
    Mu = np.zeros((m, m))
    for j, g in enumerate(idx):
        ne = 1 << int(k[g])
        for e in range(ne):
            t = loc[gid[(int(A[g]), int(B[g]), int(R[g] ^ (np.uint64(1) << np.uint64(e))))]]
            Mu[j, t] += 1.0 / ne
    return Mu


def indep_kernel(q):
    """Independence proposal: from any resident propose genotype j with probability q_j (self-proposals
    void), whose neutral stationary distribution is exactly q."""
    Mu = np.tile(q, (len(q), 1))
    np.fill_diagonal(Mu, 0.0)
    return Mu


def kernels(idx, K):
    m = len(idx)
    ML = local_kernel(idx, K)
    pi0L = gth(ML.copy())
    archs = {}
    for j, g in enumerate(idx):
        archs.setdefault((int(A[g]), int(B[g])), []).append(j)
    qA = np.zeros(m)
    archmass = {a: pi0L[js].sum() for a, js in archs.items()}
    for a, js in archs.items():
        qA[js] = archmass[a] / len(js)
    return {'L': ML, 'LR': local_kernel(idx, K, rev=1), 'GL': indep_kernel(pi0L), 'A': indep_kernel(qA),
            'U': indep_kernel(np.full(m, 1.0 / m))}, pi0L


def stationary(Mu, rho):
    return gth(Mu * rho)


def summary(phi, C, partner, idx=None):
    ii = np.arange(n) if idx is None else idx
    co = np.diag(C)[ii]
    d = dict(coop=float(phi @ co), kmean=float(phi @ k[ii]), kmin=float(phi @ kmin[ii]),
             alld=float(phi[ALLD[ii]].sum()), wsls=float(phi[WSLS[ii]].sum()),
             partner=float(phi[partner[ii]].sum()), coopmass=float(phi[co >= 0.5].sum()),
             arch={f'{a}{b}': float(phi[(A[ii] == a) & (B[ii] == b)].sum()) for a, b in ARCH},
             karch=[float(phi[k[ii] == q].sum()) for q in range(4)])
    return d


def load_C(out, eps, delta=1.0, init=0):
    fn = os.path.join(out, f'C_e{eps}_d{delta}_i{init}.npy')
    if not os.path.exists(fn):
        C = coop_matrix(A, B, R, eps, delta, init)
        np.save(fn, C)
    return np.load(fn)


def partner_flags(out, eps, bc):
    fn = os.path.join(out, f'nash_e{eps}_b{bc}.npz')
    if not os.path.exists(fn):
        loss, sc, scl = nash_flags(A, B, R, eps, bc)
        np.savez(fn, loss=loss, sc=sc, scl=scl)
    z = np.load(fn)
    nash = z['loss'] <= 1e-9
    return nash, nash & (z['scl'] >= 0.99), z


def tpt(phi, T, As, Bs):
    phi = np.maximum(phi, 1e-300)
    Q = T - np.diag(T.sum(1))
    free = ~(As | Bs)
    qp = np.zeros(len(phi)); qp[Bs] = 1.0
    qp[free] = np.linalg.solve(Q[np.ix_(free, free)], -Q[np.ix_(free, Bs)].sum(1))
    Tr = (T.T * phi[None, :]) / phi[:, None]
    Qr = Tr - np.diag(Tr.sum(1))
    qm = np.zeros(len(phi)); qm[As] = 1.0
    qm[free] = np.linalg.solve(Qr[np.ix_(free, free)], -Qr[np.ix_(free, As)].sum(1))
    f = (phi * qm)[:, None] * T * qp[None, :]
    np.fill_diagonal(f, 0.0)
    F = f[As, :].sum()
    rate = F / (phi * qm).sum()
    fnet = np.maximum(f - f.T, 0.0)
    cons = np.abs(f.sum(0)[free] - f.sum(1)[free]).max() / F
    return f, fnet, F, rate, qp, qm, cons


if __name__ == '__main__':
    task = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join('results', 'u3')
    os.makedirs(out, exist_ok=True)
    arg = sys.argv[3] if len(sys.argv) > 3 else None
    t00 = time.time()
    full = np.arange(n)

    if task == 'coop':
        load_C(out, EPS[int(arg)])
        print('coop done', arg, round(time.time() - t00), flush=True)

    if task == 'main':
        eps = EPS[int(arg)]
        C = load_C(out, eps)
        Ks, pi0L = kernels(full, 3)
        res = []
        phis = {}
        for bc in BCS:
            P = bc * C.T - C
            nash, partner, z = partner_flags(out, eps, bc)
            for cm in ('bits', 'active', 'table'):
                for kap in KAP:
                    rho = rho_matrix(P, cost_vec(kap, cm), 50, 1.0, 0, 0.1)
                    for kn, Mu in Ks.items():
                        phi = stationary(Mu, rho)
                        d = summary(phi, C, partner); d.update(eps=eps, bc=bc, kappa=kap, cost=cm, kernel=kn)
                        if kn in ('L', 'U', 'LR'):
                            T = Mu * rho; J = phi[:, None] * T
                            cs = np.diag(C) >= 0.5
                            tot = J[np.ix_(cs, ~cs)].sum()
                            d['coll_from_partner'] = float(J[np.ix_(partner & cs, ~cs)].sum() / tot) if tot > 0 else None
                            d['coll_total'] = float(tot)
                        res.append(d)
                        if cm == 'bits' and kap in (0.0, 0.01, 0.02, 0.05):
                            phis[f'{kn}_b{bc}_k{kap}'] = phi.astype(np.float32)
            print(eps, bc, round(time.time() - t00), flush=True)
        with open(os.path.join(out, f'main_e{eps}.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)
        np.savez_compressed(os.path.join(out, f'phis_e{eps}.npz'), **phis)

    if task == 'univ':
        res = []
        for eps in (0.01, 0.05):
            C = load_C(out, eps)
            for Kc in (1, 2, 3):
                ix = np.where(k <= Kc)[0]
                Ks, _ = kernels(ix, Kc)
                for bc in BCS:
                    P = (bc * C.T - C)[np.ix_(ix, ix)].copy()
                    nash, partner, z = partner_flags(out, eps, bc)
                    for cm in ('bits', 'active'):
                        for kap in KAP:
                            rho = rho_matrix(P, cost_vec(kap, cm, ix), 50, 1.0, 0, 0.1)
                            for kn, Mu in Ks.items():
                                ph = stationary(Mu, rho)
                                d = summary(ph, C, partner, ix); d.update(eps=eps, bc=bc, kappa=kap, cost=cm,
                                                                         kernel=kn, K=Kc)
                                res.append(d)
            print('univ', eps, round(time.time() - t00), flush=True)
        with open(os.path.join(out, 'univ.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)

    if task == 'fixed':
        res = []
        for eps in (0.01, 0.05):
            C = load_C(out, eps)
            for bc in (3.0, 5.0, 8.0):
                nash, partner, z = partner_flags(out, eps, bc)
                for (a, b) in [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]:
                    ix = np.where((A == a) & (B == b))[0]
                    P = (bc * C.T - C)[np.ix_(ix, ix)].copy()
                    rho = rho_matrix(P, np.zeros(len(ix)), 50, 1.0, 0, 0.1)
                    for kn, Mu in (('hamming', hamming_kernel(ix)), ('uniform', indep_kernel(np.full(len(ix), 1.0 / len(ix))))):
                        ph = stationary(Mu, rho)
                        d = summary(ph, C, partner, ix); d.update(eps=eps, bc=bc, arch=f'{a}{b}', kernel=kn)
                        res.append(d)
        with open(os.path.join(out, 'fixed.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)
        print('fixed done', round(time.time() - t00), flush=True)

    if task == 'neutral':
        res = {}
        for Kc in (1, 2, 3):
            ix = np.where(k <= Kc)[0]
            Ks, pi0L = kernels(ix, Kc)
            for kn, Mu in Ks.items():
                pi0 = gth(Mu.copy())
                J = pi0[:, None] * Mu
                res[f'{kn}_K{Kc}'] = dict(
                    arch={f'{A[g]}{B[g]}': 0.0 for g in ix},
                    kmean=float(pi0 @ k[ix]), maxmin=float(pi0.max() / pi0.min()),
                    alld=float(pi0[ALLD[ix]].sum()), wsls=float(pi0[WSLS[ix]].sum()),
                    db_violation=float(np.abs(J - J.T).max()),
                    oneway_edges=int(((Mu > 0) & (Mu.T == 0)).sum()),
                    karch=[float(pi0[k[ix] == q].sum()) for q in range(Kc + 1)])
                for g, p in zip(ix, pi0):
                    res[f'{kn}_K{Kc}']['arch'][f'{A[g]}{B[g]}'] += float(p)
        with open(os.path.join(out, 'neutral.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh, indent=1)
        print('neutral done', round(time.time() - t00), flush=True)

    if task == 'flux':
        res = []
        Ks, _ = kernels(full, 3)
        kind = np.full((n, n), -1, np.int8)
        ML = Ks['L']
        same = (A[:, None] == A[None, :]) & (B[:, None] == B[None, :])
        kind[(ML > 0) & same] = 0; kind[(ML > 0) & (k[None, :] > k[:, None])] = 1
        kind[(ML > 0) & (k[None, :] < k[:, None])] = 2
        for eps in (0.01, 0.05):
            C = load_C(out, eps); co = np.diag(C)
            for bc in (3.0, 5.0, 8.0):
                P = bc * C.T - C
                nash, partner, z = partner_flags(out, eps, bc)
                spoiler = (~nash) & (co >= 0.5)
                for kap in KAP_R:
                    rho = rho_matrix(P, cost_vec(kap, 'bits'), 50, 1.0, 0, 0.1)
                    for kn in ('L', 'LR', 'U'):
                        Mu = Ks[kn]; T = Mu * rho
                        phi = gth(T.copy())
                        J = phi[:, None] * T
                        row = dict(eps=eps, bc=bc, kappa=kap, kernel=kn)
                        for th in (0.45, 0.5, 0.6, 0.8, 0.9):
                            cs = co >= th
                            tot = J[np.ix_(cs, ~cs)].sum()
                            row[f'cfp_{th}'] = float(J[np.ix_(cs & nash, ~cs)].sum() / tot) if tot > 0 else None
                        cs = co >= 0.5
                        row['time_partner'] = float(phi[partner].sum()); row['time_spoiler'] = float(phi[spoiler].sum())
                        row['time_coop'] = float(phi[cs].sum())
                        # direct exits from the minimal WSLS genotype
                        w0 = gid[(1, 1, 9)]
                        row['wsls_direct_exit'] = float(J[w0, ~cs].sum())
                        for lab, As_, Bs_ in (('climb', ALLD, WSLS), ('collapse', WSLS, ALLD)):
                            f, fnet, F, rate, qp, qm, cons = tpt(phi, T, As_, Bs_)
                            free = ~(As_ | Bs_)
                            inflow = f.sum(0)
                            outA = f[As_, :].sum(1)
                            dd = dict(rate=float(rate), F=float(F), conservation=float(cons),
                                      qp_range=[float(qp.min()), float(qp.max())], qm_range=[float(qm.min()), float(qm.max())],
                                      exit_k=float((outA * k[As_]).sum() / outA.sum()),
                                      visits_spoiler=float(inflow[free & spoiler].sum() / F),
                                      visits_total=float(inflow[free].sum() / F),
                                      distinct_1pct=int((inflow[free] >= 0.01 * F).sum()),
                                      net_visits_total=float(fnet.sum(0)[free].sum() / F))
                            if kn == 'L':
                                dd.update({f'steps_{nm}': float(f[kind == q].sum() / F) for q, nm in enumerate(['point', 'add', 'delete'])})
                            row[lab] = dd
                        res.append(row)
                print('flux', eps, bc, round(time.time() - t00), flush=True)
        with open(os.path.join(out, 'flux.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)

    if task == 'robust':
        res = []
        variants = [('base', {}), ('N', dict(N=20)), ('N', dict(N=100)), ('N', dict(N=200)),
                    ('beta', dict(beta=0.1)), ('beta', dict(beta=0.3)), ('beta', dict(beta=3.0)), ('beta', dict(beta=10.0)),
                    ('moran', dict(rule_id=1, w=0.05)), ('moran', dict(rule_id=1, w=0.2)),
                    ('u', dict(u=(0.8, 0.15, 0.05))), ('u', dict(u=(0.8, 0.05, 0.15))), ('u', dict(u=(0.6, 0.2, 0.2))),
                    ('u', dict(u=(0.95, 0.025, 0.025)))]
        for eps, bc in ((0.01, 5.0), (0.05, 3.0), (0.01, 3.0)):
            C = load_C(out, eps); P = bc * C.T - C
            nash, partner, z = partner_flags(out, eps, bc)
            Ks0, _ = kernels(full, 3)
            for vn, kw in variants:
                kw = dict(kw); u = kw.pop('u', U_BASE)
                N = kw.get('N', 50); beta = kw.get('beta', 1.0); rid = kw.get('rule_id', 0); w = kw.get('w', 0.1)
                if u != U_BASE:
                    ML = local_kernel(full, 3, u=u); pi0 = gth(ML.copy())
                    Ks = {'L': ML, 'LR': local_kernel(full, 3, u=u, rev=1), 'GL': indep_kernel(pi0), 'U': Ks0['U']}
                else:
                    Ks = {kk_: Ks0[kk_] for kk_ in ('L', 'LR', 'GL', 'U')}
                for cm in ('bits', 'active'):
                    if cm == 'active' and vn not in ('base', 'N', 'beta'):
                        continue
                    for kap in KAP_R:
                        rho = rho_matrix(P, cost_vec(kap, cm), N, beta, rid, w)
                        for kn, Mu in Ks.items():
                            ph = stationary(Mu, rho)
                            d = summary(ph, C, partner); d.update(eps=eps, bc=bc, kappa=kap, cost=cm, kernel=kn,
                                                                  variant=vn, params={'N': N, 'beta': beta, 'rule_id': rid,
                                                                                      'w': w, 'u': list(u)})
                            res.append(d)
            print('robust', eps, bc, round(time.time() - t00), flush=True)
        with open(os.path.join(out, 'robust.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)

    if task == 'discount':
        res = []
        Ks, _ = kernels(full, 3)
        for delta in (0.9, 0.95, 0.99):
            for init in (0, 1, 2):
                C = load_C(out, 0.01, delta, init)
                for bc in (3.0, 5.0):
                    P = bc * C.T - C
                    nash, partner, z = partner_flags(out, 0.01, bc)
                    for kap in KAP_R:
                        rho = rho_matrix(P, cost_vec(kap, 'bits'), 50, 1.0, 0, 0.1)
                        for kn in ('L', 'LR', 'GL', 'U'):
                            ph = stationary(Ks[kn], rho)
                            d = summary(ph, C, partner); d.update(eps=0.01, bc=bc, kappa=kap, kernel=kn, delta=delta, init=init)
                            res.append(d)
                print('discount', delta, init, round(time.time() - t00), flush=True)
        with open(os.path.join(out, 'discount.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)

    if task == 'modeller':
        res = []
        g = lambda a, b, r: gid[(a, b, r)]
        for eps, bc, kap in ((0.01, 3.0, 0.0), (0.01, 5.0, 0.0), (0.01, 8.0, 0.0), (0.05, 5.0, 0.0),
                             (0.01, 5.0, 0.01), (0.01, 5.0, 0.02), (0.05, 3.0, 0.0), (0.001, 5.0, 0.0)):
            C = load_C(out, eps); P = bc * C.T - C
            nash, partner, z = partner_flags(out, eps, bc)
            Ks, _ = kernels(full, 3)
            rho = rho_matrix(P, cost_vec(kap, 'bits'), 50, 1.0, 0, 0.1)
            ref = stationary(Ks['L'], rho)
            row = dict(eps=eps, bc=bc, kappa=kap, open_local=float(ref @ np.diag(C)), sets={})
            # identity control: same list U3, same local kernel
            row['sets']['identity'] = dict(size=n, kernel='L', coop=float(stationary(Ks['L'], rho) @ np.diag(C)))
            agg = np.zeros(n); np.add.at(agg, minid, ref)
            order = np.argsort(-agg); cs_ = np.cumsum(agg[order])
            sel = order[:int(np.searchsorted(cs_, 0.9) + 1)]
            uniq = np.unique(minid)
            sets = {'ALLC-TFT-ALLD': ([g(0, 0, 1), g(0, 1, 2), g(0, 0, 0)], None),
                    'reactive-1': (list(np.where((A == 0) & (B == 1))[0]), 'arch'),
                    'memory-1': (list(np.where((A == 1) & (B == 1))[0]), 'arch'),
                    'complete-U2': (list(np.where(k <= 2)[0]), 'K2'),
                    'complete-U3': (list(full), 'K3'),
                    'distinct-U3': (list(uniq), None),
                    'evolution-selected': (list(sel), None)}
            for nm, (ix, lk) in sets.items():
                ix = np.array(ix)
                Pm = P[np.ix_(ix, ix)].copy()
                rr = rho_matrix(Pm, cost_vec(kap, 'bits', ix), 50, 1.0, 0, 0.1)
                ph = stationary(indep_kernel(np.full(len(ix), 1.0 / len(ix))), rr)
                row['sets'][nm] = dict(size=int(len(ix)), coop=float(ph @ np.diag(C)[ix]), kmean=float(ph @ k[ix]))
                if lk is not None:
                    Mu = hamming_kernel(ix) if lk == 'arch' else local_kernel(ix, int(lk[1]))
                    ph2 = stationary(Mu, rr)
                    row['sets'][nm]['coop_local'] = float(ph2 @ np.diag(C)[ix])
            res.append(row)
            print('modeller', eps, bc, kap, round(time.time() - t00), flush=True)
        with open(os.path.join(out, 'modeller.json'), 'w', encoding='utf8') as fh:
            json.dump(res, fh)
    print('TASK DONE', task, arg, round(time.time() - t00), flush=True)
