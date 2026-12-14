"""Individual-based validation of the small-mutation limit: pairwise-comparison imitation on
net fitness (payoff - cost), explicit mutation, burn-in discarded, alternating ALLD/WSLS starts.
Usage: python code/run_ibs2.py [worker] [n_workers] [outdir] [COOPMATRIX.npy] [steps_override]"""
import sys, os, json, time
import numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unthrottle  # noqa: F401  (Windows EcoQoS)
from core2 import enumerate_universe, neighbours

N_POP = 50


def tables(A, B, R, idx, K, kernel):
    loc = {int(g): j for j, g in enumerate(idx)}
    gid = {(int(a), int(b), int(r)): i for i, (a, b, r) in enumerate(zip(A, B, R))}
    m = len(idx)
    if kernel == 'uniform':
        NJ = np.tile(np.arange(m), (m, 1)).astype(np.int64)
        NP = np.full((m, m), 1.0 / m)
        return NJ, NP
    lists = []
    mx = 0
    for g in idx:
        NA, NB, NR, P = neighbours(A[g], B[g], R[g], K, 3, 3, 0.8, 0.1, 0.1, 0)
        js = [loc[gid[(int(a), int(b), int(r))]] for a, b, r in zip(NA, NB, NR)]
        lists.append((js, list(P))); mx = max(mx, len(js))
    NJ = -np.ones((m, mx), np.int64); NP = np.zeros((m, mx))
    for j, (js, ps) in enumerate(lists):
        NJ[j, :len(js)] = js; NP[j, :len(ps)] = ps
    return NJ, NP


@njit(cache=True)
def ibs(P, C, cost, kvec, NJ, NP, N, beta, mu, steps, burn, sample_every, seed, init, nblocks):
    np.random.seed(seed)
    m = P.shape[0]
    pop = np.full(N, init, np.int64)
    cnt = np.zeros(m, np.int64); cnt[init] = N
    pres = np.zeros(N + 1, np.int64); pres[0] = init; npres = 1
    bc = np.zeros(nblocks); bk = np.zeros(nblocks); bn = np.zeros(nblocks)
    for t in range(steps):
        i = -1; newg = -1
        if np.random.random() < mu:
            i = np.random.randint(N)
            g = pop[i]
            u = np.random.random(); cum = 0.0
            for q in range(NJ.shape[1]):
                if NJ[g, q] < 0:
                    break
                cum += NP[g, q]
                if u < cum:
                    newg = NJ[g, q]
                    break
        else:
            f = np.random.randint(N)
            mm = np.random.randint(N - 1)
            if mm >= f:
                mm += 1
            gf = pop[f]; gm = pop[mm]
            if gf != gm:
                pf = -P[gf, gf]; pm = -P[gm, gm]
                for q in range(npres):
                    tq = pres[q]
                    pf += cnt[tq] * P[gf, tq]
                    pm += cnt[tq] * P[gm, tq]
                ff = pf / (N - 1) - cost[gf]
                fm = pm / (N - 1) - cost[gm]
                if np.random.random() < 1.0 / (1.0 + np.exp(-beta * (fm - ff))):
                    i = f; newg = gm
        if i >= 0 and newg >= 0 and newg != pop[i]:
            old = pop[i]
            cnt[old] -= 1
            if cnt[old] == 0:
                for q in range(npres):
                    if pres[q] == old:
                        pres[q] = pres[npres - 1]; npres -= 1
                        break
            if cnt[newg] == 0:
                pres[npres] = newg; npres += 1
            cnt[newg] += 1
            pop[i] = newg
        if t >= burn and t % sample_every == 0:
            cs = 0.0; kk = 0.0
            for a in range(npres):
                ta = pres[a]
                kk += cnt[ta] * kvec[ta]
                for b in range(npres):
                    tb = pres[b]
                    if a == b:
                        cs += cnt[ta] * (cnt[ta] - 1) * C[ta, ta]
                    else:
                        cs += cnt[ta] * cnt[tb] * C[ta, tb]
            b = int((t - burn) * nblocks / (steps - burn))
            if b >= nblocks:
                b = nblocks - 1
            bc[b] += cs / (N * (N - 1.0)); bk[b] += kk / N; bn[b] += 1.0
    return bc / bn, bk / bn


if __name__ == '__main__':
    wi = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join('results', 'ibs')
    cfile = sys.argv[4] if len(sys.argv) > 4 else os.path.join('results', 'u3', 'C_e0.01_d1.0_i0.npy')
    steps_override = int(sys.argv[5]) if len(sys.argv) > 5 else None
    os.makedirs(out, exist_ok=True)
    A, B, R = enumerate_universe(3)
    k = A + B
    jobs = []
    STEPS = {1e-4: int(4e9), 1e-3: int(1e9), 1e-2: int(3e8)}
    for mu in (1e-4, 1e-3, 1e-2):
        for kap in (0.0, 0.02, 0.05, 0.1):
            for rep in range(4):
                jobs.append(('local', 3, kap, mu, rep))
        for kap in (0.0, 0.02):
            for rep in range(4):
                jobs.append(('local', 2, kap, mu, rep))
        if mu >= 1e-3:
            for kap in (0.0, 0.05, 0.1):
                for rep in range(4):
                    jobs.append(('uniform', 3, kap, mu, rep))
    jobs.sort(key=lambda j: -STEPS[j[3]])
    C = None
    for jn, (kern, Kc, kap, mu, rep) in enumerate(jobs):
        if jn % nw != wi:
            continue
        fn = os.path.join(out, f'ibs_{kern}_K{Kc}_k{kap}_mu{mu}_r{rep}.json')
        if os.path.exists(fn):
            continue
        if C is None:
            C = np.load(cfile)
        ix = np.where(k <= Kc)[0]
        Cs = np.ascontiguousarray(C[np.ix_(ix, ix)])
        P = 5.0 * Cs.T - Cs
        NJ, NP = tables(A, B, R, ix, Kc, kern)
        cost = kap * k[ix].astype(np.float64)
        steps = steps_override if steps_override is not None else STEPS[mu]
        sel = [(0, 0, 0), (1, 1, 9)][rep % 2]
        init = int(np.where((A[ix] == sel[0]) & (B[ix] == sel[1]) & (R[ix] == sel[2]))[0][0])
        t0 = time.time()
        bc, bk = ibs(P, Cs, cost, k[ix].astype(np.float64), NJ, NP, N_POP, 1.0, mu, steps, steps // 5, 5000,
                     7000 + jn, init, 10)
        with open(fn, 'w', encoding='utf8') as fh:
            json.dump(dict(kernel=kern, K=Kc, kappa=kap, mu=mu, rep=rep, start=list(sel), steps=steps, burn=steps // 5,
                           coop=float(bc.mean()), kmean=float(bk.mean()), block_coop=bc.tolist(), block_k=bk.tolist(),
                           seconds=time.time() - t0), fh)
        print(kern, Kc, kap, mu, rep, round(float(bc.mean()), 3), round(time.time() - t0), flush=True)
