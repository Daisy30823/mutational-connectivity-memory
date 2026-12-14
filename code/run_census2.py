"""Equilibrium census.
(1) All 197,690 genotypes with s+p<=4 and s,p<=3: statewise Bellman (exact best response) Nash test,
    self-play cooperation at the working error rate and in the rare-error limit (eps=1e-7).
(2) The 131,072 single-channel genotypes (0,4) and (4,0): necessary-condition scan implied by the
    single-channel proposition (statewise indifference of the 16-state reactive MDP; own-only rules).
Usage: python code/run_census2.py [OUTDIR] [eps_index] [bc_index]"""
import sys, os, time
import numpy as np
from numba import njit, prange
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unthrottle  # noqa: F401  (Windows EcoQoS)
from core2 import enumerate_universe, nash_check, minimal_arch, pair_stats, solve

BC = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0]
EPS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
TOL = 1e-9
EPS_SMALL = 1e-7


@njit(parallel=True, cache=True)
def census_batch(A, B, R, eps, bb, cc):
    n = A.shape[0]
    g = np.zeros(n); pi = np.zeros(n); loss = np.zeros(n); marg = np.zeros(n); sc = np.zeros(n)
    for i in prange(n):
        d = max(A[i], B[i], 1)
        g[i], pi[i], loss[i], marg[i], sc[i] = nash_check(d, A[i], B[i], R[i], eps, bb, cc)
    return g, pi, loss, marg, sc


@njit(parallel=True, cache=True)
def selfcoop_batch(A, B, R, idx, eps):
    out = np.zeros(idx.shape[0])
    for j in prange(idx.shape[0]):
        i = idx[j]
        d = max(A[i], B[i], 1)
        out[j] = pair_stats(d, A[i], B[i], R[i], A[i], B[i], R[i], eps, 1.0, 1.0, 1.0, 0)[2]
    return out


@njit(cache=True)
def reactive_indiff(p, rule, eps, bb, cc):
    """Resident (0,p,rule). Deviator MDP state = deviator's last p realised moves (2^p states).
    Returns max_o |Q*(o,1) - Q*(o,0)| (zero is necessary for a non-constant rule to be Nash)."""
    NS = 1 << p
    m = NS - 1
    q2 = np.zeros(NS)
    for o in range(NS):
        q2[o] = 1.0 - eps if (rule >> np.uint64(o)) & np.uint64(1) else eps
    pol = np.zeros(NS, np.int64)
    Q = np.zeros((NS, 2))
    for it in range(200):
        A = np.zeros((NS, NS)); rhs = np.zeros(NS)
        for o in range(NS):
            q1 = 1.0 - eps if pol[o] == 1 else eps
            rhs[o] = bb * q2[o] - cc * q1
            A[o, 0] += 1.0
            if o > 0:
                A[o, o] += 1.0
            for m1 in range(2):
                p1 = q1 if m1 == 1 else 1.0 - q1
                on = m1 | ((o << 1) & m)
                if on > 0:
                    A[o, on] -= p1
        sol = solve(A, rhs)
        h = sol.copy(); h[0] = 0.0
        ch = False
        for o in range(NS):
            for act in range(2):
                q1 = 1.0 - eps if act == 1 else eps
                v = bb * q2[o] - cc * q1
                for m1 in range(2):
                    p1 = q1 if m1 == 1 else 1.0 - q1
                    v += p1 * h[m1 | ((o << 1) & m)]
                Q[o, act] = v
            if Q[o, 1 - pol[o]] > Q[o, pol[o]] + 1e-12:
                pol[o] = 1 - pol[o]; ch = True
        if not ch:
            break
    mx = 0.0
    for o in range(NS):
        dq = abs(Q[o, 1] - Q[o, 0])
        if dq > mx:
            mx = dq
    return mx


@njit(cache=True)
def own_coop(s, rule, eps):
    """Long-run cooperation of an own-only rule (s,0,rule): chain on its own last s moves."""
    NS = 1 << s
    m = NS - 1
    T = np.zeros((NS, NS))
    for o in range(NS):
        q1 = 1.0 - eps if (rule >> np.uint64(o)) & np.uint64(1) else eps
        T[o, 1 | ((o << 1) & m)] += q1
        T[o, (o << 1) & m] += 1.0 - q1
    A = T.T - np.eye(NS)
    for j in range(NS):
        A[NS - 1, j] = 1.0
    rhs = np.zeros(NS); rhs[NS - 1] = 1.0
    v = solve(A, rhs)
    c = 0.0
    for o in range(NS):
        c += v[o] * (o & 1)
    return c


@njit(parallel=True, cache=True)
def single_channel_scan(eps, bb, cc):
    """Over all 65,536 rules of (0,4) and of (4,0): returns (#irreducible, #non-constant reactive rules
    satisfying statewise indifference within 1e-9, min indifference gap, #own-only rules that satisfy
    the Nash condition (b-c)rho >= b rho - c eps)."""
    n = 1 << 16
    gaps = np.zeros(n)
    own_ok = np.zeros(n, np.int64)
    irr = np.zeros(n, np.int64)
    for r in prange(n):
        ru = np.uint64(r)
        # irreducible = depends on the oldest bit (bit 3) of the 4-bit history
        dep = False
        for idx in range(16):
            if (idx >> 3) & 1 == 0:
                if ((ru >> np.uint64(idx)) & np.uint64(1)) != ((ru >> np.uint64(idx | 8)) & np.uint64(1)):
                    dep = True
        irr[r] = 1 if dep else 0
        if dep:
            gaps[r] = reactive_indiff(4, ru, eps, bb, cc)
            rho = own_coop(4, ru, eps)
            own_ok[r] = 1 if (bb - cc) * rho >= bb * rho - cc * eps - 1e-12 else 0
        else:
            gaps[r] = 1e9
    ni = irr.sum()
    nind = 0
    mn = 1e18
    for r in range(n):
        if irr[r] == 1:
            if gaps[r] <= 1e-9:
                nind += 1
            if gaps[r] < mn:
                mn = gaps[r]
    return ni, nind, mn, own_ok.sum()


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join('results', 'census')
    os.makedirs(out, exist_ok=True)
    eps_list = EPS if len(sys.argv) < 3 else [EPS[int(sys.argv[2])]]
    bc_list = BC if len(sys.argv) < 4 else [BC[int(sys.argv[3])]]
    A, B, R = enumerate_universe(4)
    n = len(A)
    MA = np.zeros(n, np.int64); MB = np.zeros(n, np.int64)
    for i in range(n):
        MA[i], MB[i], _ = minimal_arch(A[i], B[i], R[i])
    irr = (MA == A) & (MB == B)
    ii = np.where(irr)[0]
    Ai, Bi, Ri = A[ii], B[ii], R[ii]
    for eps in eps_list:
        for bc in bc_list:
            fn = os.path.join(out, f'census_e{eps}_b{bc}.npz')
            if os.path.exists(fn):
                continue
            t0 = time.time()
            g, pi, loss, marg, sc = census_batch(Ai, Bi, Ri, eps, bc, 1.0)
            nash = loss <= TOL
            near = (loss <= 1e-6)
            idx = np.where(near)[0]
            sc_small = selfcoop_batch(Ai, Bi, Ri, idx, EPS_SMALL)
            scl = np.full(len(ii), np.nan); scl[idx] = sc_small
            sc_gain = pi >= g - TOL   # the scalar gain criterion, for comparison
            ni, nind, mngap, nown = single_channel_scan(eps, bc, 1.0)
            np.savez_compressed(fn, idx=ii.astype(np.int32), g=g, pi=pi, loss=loss, marg=marg, sc=sc, scl=scl,
                                nash=nash, nash_gain=sc_gain,
                                sc_info=np.array([ni, nind, mngap, nown]))
            print(eps, bc, 'nash', int(nash.sum()), 'gain-crit', int(sc_gain.sum()),
                  'fullcoop partners', int((nash & (scl >= 0.99)).sum()), 'single-channel', ni, nind, mngap, nown,
                  round(time.time() - t0, 1), flush=True)
