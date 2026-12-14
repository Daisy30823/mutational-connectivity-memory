"""Exact rational Nash certificates for every full-cooperation partner of the census, and exact
cost thresholds kappa* below which a partner remains an equilibrium of the costly game (allocated-bit
cost and active-bit cost). Usage: python code/run_cert.py [OUTDIR]"""
import sys, os, json, time, glob
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unthrottle  # noqa: F401
from core2 import enumerate_universe, pair_stats, minimal_arch


def bit(r, i):
    return (r >> i) & 1


def intend(s, p, r, own, par):
    idx = (own & ((1 << s) - 1)) | ((par & ((1 << p) - 1)) << s)
    return bit(r, idx)


def frac_solve(M, v):
    n = len(v)
    M = [row[:] for row in M]; v = v[:]
    for c in range(n):
        piv = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[piv] = M[piv], M[c]; v[c], v[piv] = v[piv], v[c]
        inv = 1 / M[c][c]
        for i in range(c + 1, n):
            f = M[i][c] * inv
            if f != 0:
                for j in range(c, n):
                    M[i][j] -= f * M[c][j]
                v[i] -= f * v[c]
    x = [Fr(0)] * n
    for i in range(n - 1, -1, -1):
        s = v[i] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


def certify(s, p, r, eps, b, c):
    """Exact average-reward optimality check of the resident's own rule as the deviator's policy on the
    depth-d joint history. Returns (certified, min slack over alternative actions, gain)."""
    d = max(s, p, 1); m = (1 << d) - 1; NS = 1 << (2 * d)
    one = Fr(1)
    def trans(x, a):
        o = x & m; q = x >> d
        q1 = one - eps if a == 1 else eps
        q2 = one - eps if intend(s, p, r, q, o) == 1 else eps
        out = {}
        for m1 in (0, 1):
            p1 = q1 if m1 else one - q1
            for m2 in (0, 1):
                p2 = q2 if m2 else one - q2
                xn = (m1 | ((o << 1) & m)) | ((m2 | ((q << 1) & m)) << d)
                out[xn] = out.get(xn, Fr(0)) + p1 * p2
        return b * q2 - c * q1, out
    pol = [intend(s, p, r, x & m, x >> d) for x in range(NS)]
    M = [[Fr(0)] * NS for _ in range(NS)]; v = [Fr(0)] * NS
    for x in range(NS):
        rew, tr = trans(x, pol[x])
        v[x] = rew
        M[x][0] += 1
        if x > 0:
            M[x][x] += 1
        for xn, pr in tr.items():
            if xn > 0:
                M[x][xn] -= pr
    sol = frac_solve(M, v)
    g = sol[0]; h = [Fr(0)] + sol[1:]
    slack = None
    for x in range(NS):
        rew, tr = trans(x, 1 - pol[x])
        q = rew + sum(pr * h[xn] for xn, pr in tr.items())
        sl = g + h[x] - q
        slack = sl if slack is None or sl < slack else slack
    return slack >= 0, slack, g


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join('results', 'census')
    A, B, R = enumerate_universe(4)
    rows = []
    t0 = time.time()
    for f in sorted(glob.glob(os.path.join(out, 'census_e*_b*.npz'))):
        z = np.load(f)
        eps = float(f.split('_e')[1].split('_b')[0]); bc = float(f.split('_b')[1][:-4])
        ii = z['idx']; full = z['nash'] & (z['scl'] >= 0.99)
        near = (~z['nash']) & (z['loss'] <= 1e-6)
        epsF = Fr(str(eps)); bF = Fr(str(bc)); cF = Fr(1)
        for j in list(np.where(full)[0]) + list(np.where(near)[0]):
            g = int(ii[j])
            ok, sl, gain = certify(int(A[g]), int(B[g]), int(R[g]), epsF, bF, cF)
            rows.append(dict(eps=eps, bc=bc, s=int(A[g]), p=int(B[g]), r=int(R[g]), full=bool(full[j]), certified=bool(ok),
                             min_slack=float(sl), float_loss=float(z['loss'][j]), selfcoop=float(z['sc'][j])))
        print(eps, bc, len(rows), round(time.time() - t0), flush=True)
    with open(os.path.join(out, 'certificates.json'), 'w', encoding='utf8') as fh:
        json.dump(rows, fh, indent=1)
    # exact costly-game thresholds at selected settings (float payoffs; deviators with fewer bits)
    Aall, Ball, Rall = enumerate_universe(3)
    thr = []
    for eps, bc in ((0.01, 3.0), (0.01, 5.0), (0.01, 8.0), (0.05, 5.0), (0.001, 5.0)):
        fn = os.path.join(out, f'census_e{eps}_b{bc}.npz')
        if not os.path.exists(fn):
            continue
        z = np.load(fn)
        ii = z['idx']; full = z['nash'] & (z['scl'] >= 0.99)
        for j in np.where(full)[0]:
            g = int(ii[j]); s, p, r = int(A[g]), int(B[g]), np.uint64(R[g])
            kR = s + p
            piRR = z['pi'][j]
            best_bits = np.inf; best_act = np.inf
            ma, mb, _ = minimal_arch(s, p, r); kRm = int(ma + mb)
            for t in range(len(Aall)):
                kd = int(Aall[t] + Ball[t])
                if kd >= kR:
                    continue
                d = max(s, p, int(Aall[t]), int(Ball[t]), 1)
                pd_, _, _, _ = pair_stats(d, Aall[t], Ball[t], Rall[t], s, p, r, eps, 1.0, bc, 1.0, 0)
                best_bits = min(best_bits, (piRR - pd_) / (kR - kd))
                mda, mdb, _ = minimal_arch(Aall[t], Ball[t], Rall[t])
                kdm = int(mda + mdb)
                if kdm < kRm:
                    best_act = min(best_act, (piRR - pd_) / (kRm - kdm))
            thr.append(dict(eps=eps, bc=bc, s=s, p=p, r=int(r), kappa_star_bits=float(best_bits),
                            kappa_star_active=float(best_act)))
        print('thr', eps, bc, round(time.time() - t0), flush=True)
    with open(os.path.join(out, 'kappa_star.json'), 'w', encoding='utf8') as fh:
        json.dump(thr, fh, indent=1)
    print('DONE', round(time.time() - t0))
