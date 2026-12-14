"""Core routines: evolving strategy spaces in the noisy repeated donation game.

Genotype g = (s, p, r): s = own-move memory, p = partner-move memory, r = rule table with 2**(s+p)
entries (bit = 1 -> intend C). Table index for own history o = (o1,...,os) and partner history
q = (q1,...,qp), 1 = C, index 1 = most recent round:
    idx = sum_{i<s} o_{i+1} 2^i + sum_{j<p} q_{j+1} 2^(s+j)
Joint Markov state at depth d (d >= max(s,p) of both players):
    x = own bits (d) + 2^d * partner bits (d), own/partner from the viewpoint of player 1.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def intend(a, b, rule, own, par):
    idx = (own & ((1 << a) - 1)) | ((par & ((1 << b) - 1)) << a)
    return (rule >> np.uint64(idx)) & np.uint64(1)


@njit(cache=True)
def build_T(d, a1, b1, r1, a2, b2, r2, eps):
    NS = 1 << (2 * d)
    m = (1 << d) - 1
    T = np.zeros((NS, NS))
    for x in range(NS):
        o = x & m
        q = x >> d
        i1 = intend(a1, b1, r1, o, q)
        i2 = intend(a2, b2, r2, q, o)
        q1 = 1.0 - eps if i1 == 1 else eps
        q2 = 1.0 - eps if i2 == 1 else eps
        for m1 in range(2):
            p1 = q1 if m1 == 1 else 1.0 - q1
            for m2 in range(2):
                p2 = q2 if m2 == 1 else 1.0 - q2
                on = m1 | ((o << 1) & m)
                qn = m2 | ((q << 1) & m)
                T[x, on | (qn << d)] += p1 * p2
    return T


@njit(cache=True)
def gth(P):
    """Stationary distribution of an irreducible chain from its off-diagonal transition (or rate)
    weights, Grassmann-Taksar-Heyman state reduction (subtraction-free)."""
    n = P.shape[0]
    A = P.copy()
    for i in range(n):
        A[i, i] = 0.0
    for k in range(n - 1, 0, -1):
        s = 0.0
        for j in range(k):
            s += A[k, j]
        if s <= 0.0:
            s = 1e-300
        for i in range(k):
            A[i, k] /= s
        for i in range(k):
            aik = A[i, k]
            if aik != 0.0:
                for j in range(k):
                    A[i, j] += aik * A[k, j]
    pi = np.zeros(n)
    pi[0] = 1.0
    for k in range(1, n):
        s = 0.0
        for i in range(k):
            s += pi[i] * A[i, k]
        pi[k] = s
    tot = pi.sum()
    return pi / tot


@njit(cache=True)
def solve(A, rhs):
    n = A.shape[0]
    M = A.copy()
    v = rhs.copy()
    for k in range(n):
        p = k
        mx = abs(M[k, k])
        for i in range(k + 1, n):
            if abs(M[i, k]) > mx:
                mx = abs(M[i, k]); p = i
        if p != k:
            for j in range(n):
                tmp = M[k, j]; M[k, j] = M[p, j]; M[p, j] = tmp
            tmp = v[k]; v[k] = v[p]; v[p] = tmp
        piv = M[k, k]
        for i in range(k + 1, n):
            f = M[i, k] / piv
            if f != 0.0:
                for j in range(k, n):
                    M[i, j] -= f * M[k, j]
                v[i] -= f * v[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        s = v[i]
        for j in range(i + 1, n):
            s -= M[i, j] * x[j]
        x[i] = s / M[i, i]
    return x


@njit(cache=True)
def state_dist(d, a1, b1, r1, a2, b2, r2, eps, delta, init_mode):
    """delta >= 1: stationary distribution (GTH). delta < 1: normalised discounted occupation of
    rounds t >= 1 given a fictitious initial history: init_mode 0 = all-C, 1 = all-D,
    2 = uniform over all joint histories."""
    T = build_T(d, a1, b1, r1, a2, b2, r2, eps)
    NS = T.shape[0]
    if delta >= 1.0:
        return gth(T)
    x0 = np.zeros(NS)
    if init_mode == 0:
        x0[NS - 1] = 1.0
    elif init_mode == 1:
        x0[0] = 1.0
    else:
        x0[:] = 1.0 / NS
    A = (np.eye(NS) - delta * T).T.copy()
    rhs = (1.0 - delta) * (T.T @ x0)
    return solve(A, rhs)


@njit(cache=True)
def pair_stats(d, a1, b1, r1, a2, b2, r2, eps, delta, bb, cc, init_mode):
    v = state_dist(d, a1, b1, r1, a2, b2, r2, eps, delta, init_mode)
    c1 = 0.0; c2 = 0.0
    for x in range(v.shape[0]):
        c1 += v[x] * (x & 1)
        c2 += v[x] * ((x >> d) & 1)
    return bb * c2 - cc * c1, bb * c1 - cc * c2, c1, c2


@njit(cache=True)
def nash_check(d, a2, b2, r2, eps, bb, cc):
    """Average-reward MDP faced by a deviator (player 1) against resident (a2,b2,r2) on the depth-d
    joint history (d >= max(a2,b2)). Policy iteration from ALLD -> optimal gain g*, bias h*, Q*.
    Returns (g*, pi_RR, maxloss, minmargin, selfcoop) with
      maxloss   = max_x [max_a Q*(x,a) - Q*(x, a_R(x))]  (Nash iff maxloss <= tol), and
      minmargin = min_x [Q*(x, a_R(x)) - Q*(x, 1 - a_R(x))]."""
    NS = 1 << (2 * d)
    m = (1 << d) - 1
    q2 = np.zeros(NS)
    for x in range(NS):
        o = x & m; q = x >> d
        q2[x] = 1.0 - eps if intend(a2, b2, r2, q, o) == 1 else eps
    pol = np.zeros(NS, dtype=np.int64)
    h = np.zeros(NS)
    g = 0.0
    Q = np.zeros((NS, 2))
    for it in range(300):
        A = np.zeros((NS, NS)); rhs = np.zeros(NS)
        for x in range(NS):
            o = x & m; q = x >> d
            q1 = 1.0 - eps if pol[x] == 1 else eps
            rhs[x] = bb * q2[x] - cc * q1
            A[x, 0] += 1.0
            if x > 0:
                A[x, x] += 1.0
            for m1 in range(2):
                p1 = q1 if m1 == 1 else 1.0 - q1
                for m2 in range(2):
                    p2 = q2[x] if m2 == 1 else 1.0 - q2[x]
                    xn = (m1 | ((o << 1) & m)) | ((m2 | ((q << 1) & m)) << d)
                    if xn > 0:
                        A[x, xn] -= p1 * p2
        sol = solve(A, rhs)
        g = sol[0]
        h = sol.copy(); h[0] = 0.0
        changed = False
        for x in range(NS):
            o = x & m; q = x >> d
            for act in range(2):
                q1 = 1.0 - eps if act == 1 else eps
                val = bb * q2[x] - cc * q1
                for m1 in range(2):
                    p1 = q1 if m1 == 1 else 1.0 - q1
                    for m2 in range(2):
                        p2 = q2[x] if m2 == 1 else 1.0 - q2[x]
                        xn = (m1 | ((o << 1) & m)) | ((m2 | ((q << 1) & m)) << d)
                        val += p1 * p2 * h[xn]
                Q[x, act] = val
            if Q[x, 1 - pol[x]] > Q[x, pol[x]] + 1e-12:
                pol[x] = 1 - pol[x]
                changed = True
        if not changed:
            break
    maxloss = -1e18
    minmargin = 1e18
    for x in range(NS):
        o = x & m; q = x >> d
        aR = intend(a2, b2, r2, o, q)
        best = Q[x, 0] if Q[x, 0] > Q[x, 1] else Q[x, 1]
        loss = best - Q[x, aR]
        if loss > maxloss:
            maxloss = loss
        mg = Q[x, aR] - Q[x, 1 - aR]
        if mg < minmargin:
            minmargin = mg
    p1, p2, c1, c2 = pair_stats(d, a2, b2, r2, a2, b2, r2, eps, 1.0, bb, cc, 0)
    return g, p1, maxloss, minmargin, c1


def enumerate_universe(K, amax=3, bmax=3):
    A, B, R = [], [], []
    for k in range(K + 1):
        for a in range(0, min(k, amax) + 1):
            b = k - a
            if b > bmax:
                continue
            n = 1 << (1 << k)
            for r in range(n):
                A.append(a); B.append(b); R.append(r)
    return np.array(A, np.int64), np.array(B, np.int64), np.array(R, np.uint64)


@njit(cache=True)
def depends_on_oldest(a, b, rule, channel):
    k = a + b
    if channel == 0:
        if a == 0:
            return False
        bit = a - 1
    else:
        if b == 0:
            return False
        bit = a + b - 1
    for idx in range(1 << k):
        if (idx >> bit) & 1 == 0:
            j = idx | (1 << bit)
            if ((rule >> np.uint64(idx)) & np.uint64(1)) != ((rule >> np.uint64(j)) & np.uint64(1)):
                return True
    return False


@njit(cache=True)
def add_bit(a, b, rule, channel):
    if channel == 0:
        na, nb = a + 1, b
    else:
        na, nb = a, b + 1
    new = np.uint64(0)
    for idx in range(1 << (na + nb)):
        own = idx & ((1 << na) - 1)
        par = idx >> na
        old_idx = (own & ((1 << a) - 1)) | ((par & ((1 << b) - 1)) << a)
        if (rule >> np.uint64(old_idx)) & np.uint64(1):
            new |= np.uint64(1) << np.uint64(idx)
    return na, nb, new


@njit(cache=True)
def del_bit(a, b, rule, channel, half):
    if channel == 0:
        na, nb = a - 1, b
    else:
        na, nb = a, b - 1
    new = np.uint64(0)
    for idx in range(1 << (na + nb)):
        own = idx & ((1 << na) - 1)
        par = idx >> na
        if channel == 0:
            own_old = own | (half << na)
            par_old = par
        else:
            own_old = own
            par_old = par | (half << nb)
        old_idx = own_old | (par_old << a)
        if (rule >> np.uint64(old_idx)) & np.uint64(1):
            new |= np.uint64(1) << np.uint64(idx)
    return na, nb, new


@njit(cache=True)
def minimal_arch(a, b, rule):
    ca = np.int64(a); cb = np.int64(b); cr = np.uint64(rule)
    changed = True
    while changed:
        changed = False
        if ca > 0 and not depends_on_oldest(ca, cb, cr, 0):
            t1, t2, t3 = del_bit(ca, cb, cr, 0, 0)
            ca = np.int64(t1); cb = np.int64(t2); cr = np.uint64(t3); changed = True
        if cb > 0 and not depends_on_oldest(ca, cb, cr, 1):
            t1, t2, t3 = del_bit(ca, cb, cr, 1, 0)
            ca = np.int64(t1); cb = np.int64(t2); cr = np.uint64(t3); changed = True
    return ca, cb, cr


@njit(cache=True)
def neighbours(a, b, rule, K, amax, bmax, u_pt, u_add, u_del, reversible):
    """Local mutation kernel. reversible=0: destructive deletions (either half of the table kept,
    u_del/4 each per channel). reversible=1: deletion possible only when the rule ignores the oldest
    bit of the channel (exact inverse of a duplication), u_del/2 per channel. Void events omitted."""
    k = a + b
    ne = 1 << k
    nmax = ne + 6
    NA = np.zeros(nmax, np.int64); NB = np.zeros(nmax, np.int64)
    NR = np.zeros(nmax, np.uint64); P = np.zeros(nmax)
    c = 0
    for e in range(ne):
        NA[c] = a; NB[c] = b; NR[c] = rule ^ (np.uint64(1) << np.uint64(e)); P[c] = u_pt / ne; c += 1
    for ch in range(2):
        if k < K and ((ch == 0 and a < amax) or (ch == 1 and b < bmax)):
            na, nb, nr = add_bit(a, b, rule, ch)
            NA[c] = na; NB[c] = nb; NR[c] = nr; P[c] = u_add / 2.0; c += 1
    for ch in range(2):
        if (ch == 0 and a > 0) or (ch == 1 and b > 0):
            if reversible == 0:
                for half in range(2):
                    na, nb, nr = del_bit(a, b, rule, ch, half)
                    NA[c] = na; NB[c] = nb; NR[c] = nr; P[c] = u_del / 4.0; c += 1
            else:
                if not depends_on_oldest(a, b, rule, ch):
                    na, nb, nr = del_bit(a, b, rule, ch, 0)
                    NA[c] = na; NB[c] = nb; NR[c] = nr; P[c] = u_del / 2.0; c += 1
    return NA[:c], NB[:c], NR[:c], P[:c]


@njit(cache=True)
def log_fix_prob(pMM, pMR, pRM, pRR, N, beta, rule_id, w):
    """log fixation probability of a single mutant M in resident R (population N), log-sum-exp form.
    Arguments are net fitness values (payoff minus cost). rule_id 0: pairwise comparison (Fermi);
    rule_id 1: Moran birth-death with reproductive fitness 1 + w*f (requires 1 + w*f > 0)."""
    lp = 0.0
    mx = 0.0
    terms = np.zeros(N)
    for i in range(1, N):
        fM = ((i - 1) * pMM + (N - i) * pMR) / (N - 1.0)
        fR = (i * pRM + (N - i - 1) * pRR) / (N - 1.0)
        if rule_id == 0:
            lp += -beta * (fM - fR)
        else:
            lp += np.log((1.0 + w * fR) / (1.0 + w * fM))
        terms[i] = lp
        if lp > mx:
            mx = lp
    s = 0.0
    for i in range(N):
        s += np.exp(terms[i] - mx)
    return -(mx + np.log(s))


@njit(cache=True)
def fix_prob(pMM, pMR, pRM, pRR, N, beta, rule_id, w):
    lr = log_fix_prob(pMM, pMR, pRM, pRR, N, beta, rule_id, w)
    if lr < -690.0:
        return 1e-300
    return np.exp(lr)
