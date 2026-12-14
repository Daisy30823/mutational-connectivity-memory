"""Compute manuscript summary statistics and supplementary tables (Tables S1-S8) from stored outputs.
Usage: python code/make_numbers2.py [RESDIR] [OUTDIR]"""
import sys, os, json, glob, math, csv
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core2

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'tables'
os.makedirs(OUT, exist_ok=True)
NUM = {}


def f(x, d=3):
    return f'{x:.{d}f}'


def sci(x, d=2):
    if x == 0:
        return '0'
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(m, d - 1) >= 10:
        m /= 10; e += 1
    return f'{m:.{d - 1}f}e{e}'


def put(k, v):
    NUM[k] = v


def write_csv(name, header, data_rows):
    with open(os.path.join(OUT, name), 'w', newline='', encoding='utf8') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(data_rows)


# census
A4, B4, R4 = core2.enumerate_universe(4)
put('census_all', f'{len(A4):,}')
cen = []
for fn in sorted(glob.glob(os.path.join(RES, 'census', 'census_e*_b*.npz'))):
    e = float(fn.split('_e')[1].split('_b')[0]); b = float(fn.split('_b')[1][:-4]); z = np.load(fn)
    ix = z['idx']; nash = z['nash']; full = nash & (z['scl'] >= 0.99); a = A4[ix]; bb = B4[ix]
    cen.append(dict(eps=e, bc=b, n_irr=len(ix), n_nash=int(nash.sum()), n_gain=int(z['nash_gain'].sum()), n_full=int(full.sum()),
                    f11=int((full & (a == 1) & (bb == 1)).sum()), f22=int((full & (a == 2) & (bb == 2)).sum()),
                    fother=int((full & ~(((a == 1) & (bb == 1)) | ((a == 2) & (bb == 2)))).sum()),
                    ncoop=int((nash & (z['sc'] >= 0.5)).sum()),
                    cyc=[float(v) for v in z['sc'][nash & (z['sc'] >= 0.5) & ~full]],
                    kstar=int((a + bb)[full].min()) if full.any() else None,
                    minmarg=float(z['marg'][full].min()) if full.any() else None, sc=z['sc_info'].tolist()))
CEN = pd.DataFrame(cen)
assert len(CEN) == 49 and (CEN.fother == 0).all()
put('census_irred', f'{int(CEN.n_irr.iloc[0]):,}')
put('census_settings', str(len(CEN)))
put('sc_rules', f'{int(CEN.sc.iloc[0][0]):,}')
assert all(s[1] == 0 and s[3] == 0 for s in CEN.sc)
put('sc_mingap', f(min(s[2] for s in CEN.sc), 2))
base = CEN[(CEN.eps == 0.01) & (CEN.bc == 5.0)].iloc[0]
put('n22_base', str(base.f22)); put('n22_max', str(int(CEN.f22.max())))
g001 = CEN[CEN.eps == 0.001]
extra = (g001.n_gain - g001.n_nash).unique()
put('gain_extra', str(int(extra[0])) if len(extra) == 1 else f'{int(extra.min())}--{int(extra.max())}')
assert ((CEN[CEN.eps > 0.001].n_gain - CEN[CEN.eps > 0.001].n_nash) == 0).all()
cyc = [v for l in CEN[CEN.eps == 0.01].cyc for v in l]
put('cyc_min', f(min(cyc))); put('cyc_max', f(max(cyc)))
put('cyc_range', f(min(cyc)) if f(min(cyc)) == f(max(cyc)) else f'between {f(min(cyc))} and {f(max(cyc))}')
t_s2 = []
for _, r in CEN.iterrows():
    ks_str = '--' if r.kstar is None or (isinstance(r.kstar, float) and np.isnan(r.kstar)) else str(int(r.kstar))
    mm_str = '--' if r.minmarg is None or (isinstance(r.minmarg, float) and np.isnan(r.minmarg)) else f(r.minmarg)
    t_s2.append([f'{r.eps:g}', f'{r.bc:g}', int(r.n_nash), int(r.n_gain), int(r.f11), int(r.f22), int(r.ncoop), ks_str, mm_str])
write_csv('TableS2_census.csv',
          ['eps', 'bc', 'equilibria', 'gain_test', 'partners_11', 'partners_22', 'coop_eq', 'k_star', 'min_margin'],
          t_s2)

# knife-edge validation of the single-channel scan and gain-test example
import run_census2 as RC
kn = RC.single_channel_scan(1.0 / 6.0, 1.5, 1.0)
put('sc_knife', str(int(kn[1])))
a, b, r = 1, 1, np.uint64(9)
for ch in (0, 1, 0, 1):
    a, b, r = core2.add_bit(a, b, r, ch)
ex = core2.nash_check(3, a, b, r ^ (np.uint64(1) << np.uint64(22)), 0.001, 5.0, 1.0)
put('gain_example_loss', f(ex[2]))

with open(os.path.join(RES, 'census', 'certificates.json'), encoding='utf8') as fh:
    cert = pd.DataFrame(json.load(fh))
cf = cert[cert.full]
assert cf.certified.all() and len(cf) == CEN.n_full.sum()
put('n_cert', str(len(cf))); put('cert_minslack', f(cf.min_slack.min(), 4))
assert not cert[~cert.full].certified.any()
put('wsls_thr_e001', f(1 + 1 / (1 - 0.02) ** 2, 3)); put('wsls_thr_e02', f(1 + 1 / (1 - 0.4) ** 2, 3))

with open(os.path.join(RES, 'census', 'kappa_star.json'), encoding='utf8') as fh:
    KS = pd.DataFrame(json.load(fh))
assert (KS.kappa_star_bits - KS.kappa_star_active).abs().max() < 1e-12
kb = KS[(KS.eps == 0.01) & (KS.bc == 5.0)]
put('ks_wsls_base', f(float(kb[kb.r == 9].kappa_star_bits.iloc[0]), 2))
k22 = kb[kb.r != 9].kappa_star_bits
put('ks22_min_base', sci(float(k22.min()), 1)); put('ks22_max_base', f(float(k22.max()), 2))
DESC = {(1, 1, 9): 'WSLS', (2, 2, 33825): 'AON2'}
lab = {(1, 1): 'CC', (1, 0): 'CD', (0, 1): 'DC', (0, 0): 'DD'}


def outcomes(s, p, rr):
    if (s, p) == (1, 1):
        return ', '.join(lab[(i & 1, i >> 1)] for i in range(4) if (rr >> i) & 1)
    out = []
    for idx in range(16):
        if (rr >> idx) & 1:
            o1, o2, q1, q2 = idx & 1, (idx >> 1) & 1, (idx >> 2) & 1, (idx >> 3) & 1
            out.append(lab[(o1, q1)] + '|' + lab[(o2, q2)])
    return ', '.join(out)


zb = np.load(os.path.join(RES, 'census', 'census_e0.01_b5.0.npz'))
full = zb['nash'] & (zb['scl'] >= 0.99)
t_s3 = []
for j in np.where(full)[0]:
    g = int(zb['idx'][j]); s, p, rr = int(A4[g]), int(B4[g]), int(R4[g])
    nm = DESC.get((s, p, rr), str(rr))
    ksr = float(kb[kb.r == rr].kappa_star_bits.iloc[0])
    t_s3.append([f'({s},{p})', nm, outcomes(s, p, rr), f(zb['sc'][j]), f(zb['marg'][j]),
                 sci(ksr, 2) if ksr < 1e-3 else f(ksr, 4)])
write_csv('TableS3_partners.csv',
          ['arch', 'rule', 'cooperates_after', 'self_coop', 'margin', 'kappa_star'],
          t_s3)

t_s4 = []
for rr in sorted(KS.r.unique(), key=lambda x: (x != 9, x)):
    vals = []
    for (e, b) in ((0.01, 3.0), (0.01, 5.0), (0.01, 8.0), (0.05, 5.0), (0.001, 5.0)):
        q = KS[(KS.eps == e) & (KS.bc == b) & (KS.r == rr)]
        vals.append('--' if len(q) == 0 else (sci(float(q.kappa_star_bits.iloc[0]), 2) if q.kappa_star_bits.iloc[0] < 1e-3 else f(float(q.kappa_star_bits.iloc[0]), 4)))
    rname = 'WSLS' if rr == 9 else ('AON2' if rr == 33825 else str(rr))
    t_s4.append([rname] + vals)
write_csv('TableS4_kstar.csv',
          ['rule', 'e0.01_b3', 'e0.01_b5', 'e0.01_b8', 'e0.05_b5', 'e0.001_b5'],
          t_s4)

# U3 exact
A3, B3, R3 = core2.enumerate_universe(3)
put('n_u3', f'{len(A3):,}')
m_rows = []
for fn in sorted(glob.glob(os.path.join(RES, 'u3', 'main_e*.json'))):
    with open(fn, encoding='utf8') as fh:
        m_rows.extend(json.load(fh))
M = pd.DataFrame(m_rows)


def u3(kern, kap=0.0, eps=0.01, bc=5.0, cost='bits', col='coop'):
    q = M[(M.eps == eps) & (M.bc == bc) & (M.cost == cost) & (M.kernel == kern) & (np.isclose(M.kappa, kap))]
    assert len(q) == 1, (kern, kap, eps, bc, cost, len(q))
    return float(q[col].iloc[0])


for kn in ('L', 'LR', 'GL', 'A', 'U'):
    put(f'u3_{kn}_coop', f(u3(kn)))
put('u3_L_k', f(u3('L', col='kmean'), 2))
put('gap_L_GL', f(u3('GL') - u3('L')))
with open(os.path.join(RES, 'u3', 'neutral.json'), encoding='utf8') as fh:
    NT = json.load(fh)
put('U_k3_mass', f(NT['U_K3']['karch'][3]))
n_set = 0; n_ok = 0
for (e, b), q in M[(M.cost == 'bits') & (M.kappa == 0)].groupby(['eps', 'bc']):
    c = {r.kernel: r.coop for r in q.itertuples()}
    if c['U'] < 0.1:
        continue
    n_set += 1; n_ok += int(c['L'] < c['LR'] < c['U'])
put('n_order_settings', str(n_set)); put('n_order_ok', str(n_ok))
put('L_k001', f(u3('L', 0.01))); put('L_k002', f(u3('L', 0.02))); put('L_k005', f(u3('L', 0.05)))
qlr = M[(M.eps == 0.01) & (M.bc == 5.0) & (M.cost == 'bits') & (M.kernel == 'LR')].sort_values('kappa')
put('LR_peak', f(qlr.coop.max())); put('LR_peak_k', f'{float(qlr.kappa.iloc[int(np.argmax(qlr.coop.values))]):g}')
put('U_k02', f(u3('U', 0.2)))
qu = M[(M.eps == 0.01) & (M.bc == 5.0) & (M.cost == 'bits') & (M.kernel == 'U')].sort_values('kappa')
assert np.all(np.diff(qu[qu.kappa <= 0.2].coop.values) > 0)
put('U_collapse_k', f"{float(qu[(qu.kappa > 0.2) & (qu.coop < 0.05)].kappa.min()):g}")
put('act_k001', f(u3('L', 0.01, cost='active'))); put('tab_k001', f(u3('L', 0.01, cost='table')))
put('act_k01', f(u3('L', 0.1, cost='active')))
qt = M[(M.eps == 0.01) & (M.bc == 5.0) & (M.cost == 'table') & (M.kernel == 'L')].sort_values('kappa')
put('tab_peak', f(qt.coop.max())); put('tab_peak_k', f'{float(qt.kappa.iloc[int(np.argmax(qt.coop.values))]):g}')
qa = M[(M.eps == 0.01) & (M.bc == 5.0) & (M.cost == 'active') & (M.kernel == 'L') & (M.kappa <= 0.1)].sort_values('kappa')
assert np.all(np.diff(qa.coop.values) > 0)
qb = M[(M.eps == 0.01) & (M.bc == 5.0) & (M.cost == 'bits') & (M.kernel == 'L') & (M.kappa <= 0.2)].sort_values('kappa')
assert np.all(np.diff(qb.coop.values) < 0)

with open(os.path.join(RES, 'u3', 'fixed.json'), encoding='utf8') as fh:
    FX = pd.DataFrame(json.load(fh))
fb = FX[(FX.eps == 0.01) & (FX.bc == 5.0)].pivot_table(index='arch', columns='kernel', values='coop')
d = fb.hamming - fb.uniform
put('fix_min', f'{d.min():+.2f}'); put('fix_max', f'{d.max():+.2f}')
put('fix11', f(fb.loc['11', 'hamming']))

with open(os.path.join(RES, 'u3', 'modeller.json'), encoding='utf8') as fh:
    MD = json.load(fh)
mb = [r for r in MD if r['eps'] == 0.01 and r['bc'] == 5.0 and r['kappa'] == 0.0][0]
assert abs(mb['sets']['identity']['coop'] - mb['open_local']) < 1e-12
put('u2_L', f(mb['sets']['complete-U2']['coop_local'])); put('u2_U', f(mb['sets']['complete-U2']['coop']))
put('sel_size', str(mb['sets']['evolution-selected']['size'])); put('sel_coop', f(mb['sets']['evolution-selected']['coop']))

t_s6 = []
for r in MD:
    S = r['sets']
    cell = lambda k: f(S[k]['coop']) + (f" ({f(S[k]['coop_local'])})" if 'coop_local' in S[k] else '')
    t_s6.append([f"{r['eps']:g}, {r['bc']:g}, {r['kappa']:g}", f(r['open_local'])] +
                [cell(k) for k in ('ALLC-TFT-ALLD', 'reactive-1', 'memory-1', 'complete-U2', 'complete-U3', 'evolution-selected')])
write_csv('TableS6_modeller.csv',
          ['setting_eps_bc_kappa', 'evolving_L', 'ALLC_TFT_ALLD', 'reactive_1', 'memory_1', 'U2', 'U3', 'evolution_selected'],
          t_s6)

t_s5 = []
for kn in ('L', 'LR', 'GL', 'A', 'U'):
    v = NT[f'{kn}_K3']
    t_s5.append([kn, f(v['kmean'], 2), f"{v['maxmin']:.1f}", f(v['alld']), f(v['wsls'], 4)])
write_csv('TableS5_kernels.csv',
          ['kernel', 'mean_bits', 'max_min', 'alld_class', 'wsls_class'],
          t_s5)
put('L_oneway', f"{NT['L_K3']['oneway_edges']:,}"); put('L_maxmin', f"{NT['L_K3']['maxmin']:.0f}"); put('L_alld_prior', f(NT['L_K3']['alld']))

# episode durations (mutation events) from flux balance, and kernel ordering at b/c >= 5
for kn in ('L', 'LR', 'U'):
    cm = u3(kn, col='coopmass'); ctot = u3(kn, col='coll_total')
    put(f'dur_coop_{kn}', f'{cm / ctot:.0f}'); put(f'dur_def_{kn}', f'{(1 - cm) / ctot:.0f}')
qq = M[(M.cost == 'bits') & (M.kappa == 0)].pivot_table(index=['eps', 'bc'], columns='kernel', values='coop')
hi = qq[qq.index.get_level_values(1) >= 5]
put('n_hi_settings', str(len(hi))); put('n_hi_Lmin', str(int((hi.L < hi[['LR', 'GL', 'A', 'U']].min(axis=1)).sum())))
put('loc_gap_min', f(float((hi.GL - hi.L).min()), 2)); put('loc_gap_max', f(float((hi.GL - hi.L).max()), 2))
lo = qq[qq.index.get_level_values(1) <= 3]
put('lo_max_coop', f(float(lo.max().max()), 2))

# flux
with open(os.path.join(RES, 'u3', 'flux.json'), encoding='utf8') as fh:
    FL = json.load(fh)
fl = {(r['kernel'], r['kappa']): r for r in FL if r['eps'] == 0.01 and r['bc'] == 5.0}
L0 = fl[('L', 0.0)]
put('cfp_L', sci(L0['cfp_0.5'], 2) if L0['cfp_0.5'] > 0 else '0')
ct = u3('L', col='coll_total')
put('wsls_exit_L', sci(L0['wsls_direct_exit'] / ct, 2) if L0['wsls_direct_exit'] > 0 else 'none')
put('collapse_k', f(L0['collapse']['exit_k'], 2)); put('collapse_visits', f(L0['collapse']['visits_total'], 1))
put('collapse_spoil', f(L0['collapse']['visits_spoiler'], 1))
put('tpt_cons', sci(max(abs(r[l]['conservation']) for r in FL for l in ('climb', 'collapse')) + 1e-300, 1))

import run_u3v2 as U3m
gid3 = {(int(a), int(b), int(r)): i for i, (a, b, r) in enumerate(zip(A3, B3, R3))}
C = U3m.load_C(os.path.join(RES, 'u3'), 0.01)
P = 5.0 * C.T - C; wi = gid3[(1, 1, 9)]
NA, NB, NR, PP = core2.neighbours(1, 1, np.uint64(9), 3, 3, 3, 0.8, 0.1, 0.1, 0)
best = 0.0
for a, b, r in zip(NA, NB, NR):
    j = gid3[(int(a), int(b), int(r))]
    if C[j, j] < 0.5:
        best = max(best, core2.fix_prob(P[j, j], P[j, wi], P[wi, j], P[wi, wi], 50, 1.0, 0, 0.1))
put('rho_wsls_mut', sci(best, 2))
t_s7 = []
for kn in ('L', 'LR', 'U'):
    for kap in (0.0, 0.01, 0.02, 0.05):
        r = fl[(kn, kap)]
        t_s7.append([kn, f'{kap:g}', f(r['climb']['visits_total'], 1), f(r['collapse']['visits_total'], 1),
                     f(r['collapse']['visits_spoiler'], 1), f(r['collapse']['exit_k'], 2),
                     sci(r['cfp_0.5'], 1) if r['cfp_0.5'] > 0 else '0',
                     sci(r['cfp_0.8'], 1) if r['cfp_0.8'] > 0 else '0'])
write_csv('TableS7_flux.csv',
          ['kernel', 'kappa', 'climb_visits', 'collapse_visits', 'collapse_spoilers', 'exit_bits', 'from_eq_0.5', 'from_eq_0.8'],
          t_s7)


# neutral architecture theory
def neutral_k(K, m, kap, N=50, beta=1.0):
    th = math.exp(-beta * (N - 1) * kap)
    ar = [(s, p) for s in range(m + 1) for p in range(m + 1) if s + p <= K]
    wts = np.array([th ** (s + p) for s, p in ar]); wts /= wts.sum()
    return float(sum(wv * (s + p) for wv, (s, p) in zip(wts, ar)))


for K in (3, 4, 5, 6):
    put(f'nt_K{K}', f(neutral_k(K, 3, 0.0), 2))
put('nt_tri4', f(neutral_k(4, 4, 0.0), 2)); put('nt_K2', f(neutral_k(2, 3, 0.0), 2))
with open(os.path.join(RES, 'u3', 'univ.json'), encoding='utf8') as fh:
    UVf = pd.DataFrame(json.load(fh))
u2k = UVf[(UVf.eps == 0.01) & (UVf.bc == 5.0) & (UVf.cost == 'bits') & (UVf.kernel == 'L') & (UVf.kappa == 0) & (UVf.K == 2)].kmean.iloc[0]
put('u2_L_k', f(float(u2k), 2))
for kap, nm in ((0.01, 'k001'), (0.02, 'k002')):
    th = math.exp(-49 * kap); put(f'nt_inf_{nm}', f(2 * th / (1 - th), 2))
t_s1 = []
for lbl, K, m in (('s+p<=1', 1, 3), ('s+p<=2', 2, 3), ('s+p<=3', 3, 3), ('s+p<=4, box', 4, 3), ('s+p<=4, unclipped', 4, 4),
                  ('s+p<=5, box', 5, 3), ('s+p<=6, box', 6, 3), ('unbounded', 60, 60)):
    t_s1.append([lbl] + [f(neutral_k(K, m, kap), 2) for kap in (0.0, 0.005, 0.01, 0.02, 0.05)])
write_csv('TableS1_neutral.csv',
          ['cap', 'kappa_0', 'kappa_0.005', 'kappa_0.01', 'kappa_0.02', 'kappa_0.05'],
          t_s1)

# KMC
KM = []
for fn in sorted(glob.glob(os.path.join(RES, 'kmc', '*.json'))):
    with open(fn, encoding='utf8') as fh:
        dd = json.load(fh)
    c = dd['cfg']
    KM.append(dict(name=c['name'].rsplit('_r', 1)[0], coop=dd['coop'], k=dd['kmean'], bc_=np.array(dd['batch_coop'])))
KM = pd.DataFrame(KM)


def kmc_label(nm):
    p = nm.split('_'); kind = p[0]; K = p[1][1:]; kap = [x for x in p if x.startswith('k') and x[1:2].isdigit()][-1][1:]
    extra = ''
    if kind == 'eps':
        extra = f", eps={p[2][1:]}"
    if kind == 'bc':
        extra = f", b/c={float(p[2][1:]):g}"
    base = {'box': f'K={K}', 'tri': f'K={K} unclipped', 'rev': f'K={K} reversible', 'act': f'K={K} active-bit cost',
            'aon': f'K={K} AON2 start', 'long': f'K={K} long chains', 'eps': f'K={K}', 'bc': f'K={K}'}[kind]
    return f"{base}{extra}, kappa={float(kap):g}"


def rhat(chains):
    """rank-normalized split R-hat on batch means (Vehtari et al. 2021), chains: list of arrays."""
    from scipy.stats import rankdata, norm
    sp = []
    for x in chains:
        h = len(x) // 2; sp += [x[:h], x[h:2 * h]]
    X = np.array(sp); m, n = X.shape
    z = norm.ppf((rankdata(X.ravel()).reshape(X.shape) - 3 / 8) / (X.size + 1 / 4))

    def rh(Y):
        W = Y.var(axis=1, ddof=1).mean(); Bv = n * Y.mean(axis=1).var(ddof=1)
        return math.sqrt(((n - 1) / n * W + Bv / n) / W)
    zf = norm.ppf((rankdata(np.abs(X - np.median(X)).ravel()).reshape(X.shape) - 3 / 8) / (X.size + 1 / 4))
    return max(rh(z), rh(zf))


KS2 = []
for nm, q in KM.groupby('name'):
    se = q.coop.std(ddof=1) / math.sqrt(len(q)) if len(q) > 1 else float('nan')
    KS2.append(dict(name=nm, n=len(q), coop=q.coop.mean(), se=se, k=q.k.mean(), kse=q.k.std(ddof=1) / math.sqrt(len(q)),
                    rhat=rhat(list(q.bc_)) if len(q) > 1 else float('nan')))
KS2 = pd.DataFrame(KS2).set_index('name')
KS2.to_csv(os.path.join(OUT, 'kmc_summary.csv'))


def km(nm, col='coop', d=3):
    return f(float(KS2.loc[nm, col]), d)


put('kmc_k_K4', km('box_K4_k0.0', 'k', 2)); put('kmc_k_tri4', km('tri_K4_k0.0', 'k', 2)); put('kmc_k_K6', km('box_K6_k0.0', 'k', 2))
for kap, nm in ((0.01, 'k001'), (0.02, 'k002')):
    key = f'box_K6_k{kap}'
    put(f'kmc_excess_{nm}', f(float(KS2.loc[key, 'k']) - neutral_k(6, 3, kap), 2))
for K in (3, 4, 5, 6):
    put(f'kmc_c_K{K}', km(f'box_K{K}_k0.0')); put(f'kmc_c_K{K}_k002', km(f'box_K{K}_k0.02'))
put('kmc_c_tri4', km('tri_K4_k0.0'))
put('kmc_rev_K6', km('rev_K6_k0.0')); put('kmc_rev_K6_k', km('rev_K6_k0.0', 'k', 2))
shifts = [abs(float(KS2.loc[f'box_K{K}_k0.0', 'k']) - neutral_k(K, 3, 0.0)) for K in (3, 4, 5, 6) if f'box_K{K}_k0.0' in KS2.index]
if 'tri_K4_k0.0' in KS2.index:
    shifts.append(abs(float(KS2.loc['tri_K4_k0.0', 'k']) - neutral_k(4, 4, 0.0)))
shifts.append(abs(float(NUM['u3_L_k']) - 2.0))
put('max_sel_shift', f(max(shifts), 2))
put('kmc_max_se', f(float(KS2.se.max()), 3))
ne = [0, 0]
for fn in sorted(glob.glob(os.path.join(RES, 'kmc', 'box_K6_k0.0_r*.json'))):
    with open(fn, encoding='utf8') as fh:
        dd = json.load(fh)
    ne[0] += dd['n_exit']; ne[1] += dd['n_exit_nash']
put('kmc_exits', f'{ne[0]:,}'); put('kmc_exits_nash', f'{ne[1]:,}'); put('kmc_max_rhat', f(float(KS2.rhat.max()), 2))
t_s8 = []
for nm, r in KS2.iterrows():
    t_s8.append([kmc_label(nm), int(r.n), f'{f(r.coop)} +/- {f(r.se)}', f'{f(r.k, 2)} +/- {f(r.kse, 2)}', f(r.rhat, 2)])
write_csv('TableS8_kmc.csv',
          ['setting', 'chains', 'cooperation', 'mean_bits', 'rhat_coop'],
          t_s8)

# IBS
IB = []
for fn in sorted(glob.glob(os.path.join(RES, 'ibs', '*.json'))):
    with open(fn, encoding='utf8') as fh:
        IB.append(json.load(fh))
if IB:
    IB = pd.DataFrame(IB)
    def ib(kern, K, kap, mu):
        q = IB[(IB.kernel == kern) & (IB.K == K) & (np.isclose(IB.kappa, kap)) & (np.isclose(IB.mu, mu))]
        assert len(q) == 4, (kern, K, kap, mu, len(q))
        return f(q.coop.mean()) + f" +/- {f(q.coop.std(ddof=1) / math.sqrt(len(q)))}", q.coop.mean()
    put('ibs_L_mu4', ib('local', 3, 0.0, 1e-4)[0]); put('ibs_L2_mu4', ib('local', 2, 0.0, 1e-4)[0])
    put('ibs_L_mu3', ib('local', 3, 0.0, 1e-3)[0]); put('ibs_U_mu3', ib('uniform', 3, 0.0, 1e-3)[0])
    put('ibs_L_mu2', ib('local', 3, 0.0, 1e-2)[0])
    for mu in (1e-4, 1e-3, 1e-2):
        v = [ib('local', 3, kp, mu)[1] for kp in (0.0, 0.02, 0.05, 0.1)]
        assert all(np.diff(v) < 0), ('local cost sign', mu, v)
    for mu in (1e-3, 1e-2):
        v = [ib('uniform', 3, kp, mu)[1] for kp in (0.0, 0.05, 0.1)]
        assert all(np.diff(v) > 0), ('uniform cost sign', mu, v)
    IB.drop(columns=['block_coop', 'block_k']).to_csv(os.path.join(OUT, 'ibs_summary.csv'), index=False)

# discounting
DSf = os.path.join(RES, 'u3', 'discount.json')
if os.path.exists(DSf):
    with open(DSf, encoding='utf8') as fh:
        DS = pd.DataFrame(json.load(fh))
    z = DS[DS.kappa == 0].pivot_table(index=['bc', 'delta', 'init'], columns='kernel', values='coop')
    nL = int((z.L < z[['LR', 'GL', 'U']].min(axis=1)).sum())
    q = z.loc[5.0]
    put('disc_n_Lmin', str(nL)); put('disc_n_total', str(len(z)))
    put('disc_b5_d09_allC', f(q.loc[(0.9, 0), 'L']))
    put('disc_b5_d09_allD', f(q.loc[(0.9, 1), 'L']))
    put('disc_b5_d09_unif', f(q.loc[(0.9, 2), 'L']))

# parameter perturbations
RBf = os.path.join(RES, 'u3', 'robust.json')
if os.path.exists(RBf):
    with open(RBf, encoding='utf8') as fh:
        RB = pd.DataFrame(json.load(fh))
    RB['lab'] = [v if v == 'base' else (f"N={p['N']}" if v == 'N' else (f"beta={p['beta']:g}" if v == 'beta' else (f"Moran w={p['w']:g}" if v == 'moran' else 'u=' + '/'.join(f'{x:g}' for x in p['u'])))) for v, p in zip(RB.variant, RB.params)]
    z = RB[(RB.cost == 'bits') & (RB.kappa == 0)].pivot_table(index=['eps', 'bc', 'lab'], columns='kernel', values='coop')
    nlow = int((z.L <= z[['LR', 'GL', 'U']].min(axis=1) + 1e-12).sum())
    zb_r = z.loc[(0.01, 5.0)]
    for lab_k, nm in (('beta=0.1', 'b01'), ('beta=10', 'b10'), ('N=200', 'N200'), ('N=20', 'N20'),
                      ('Moran w=0.05', 'mor005'), ('Moran w=0.2', 'mor02')):
        put(f'rb_{nm}_L', f(zb_r.loc[lab_k, 'L'])); put(f'rb_{nm}_GL', f(zb_r.loc[lab_k, 'GL']))
    put('rb_nlow', str(nlow)); put('rb_ncell', str(len(z)))
    put('rb_max_excess', f(float((z.L - z[['LR', 'GL', 'U']].min(axis=1)).max()), 3))
    put('rb_u_del_heavy_L', f(zb_r.loc['u=0.8/0.05/0.15', 'L']))
    put('rb_u_add_heavy_L', f(zb_r.loc['u=0.8/0.15/0.05', 'L']))

# numerical checks
from numba import njit


@njit(cache=True)
def simulate(d, a1, b1, r1, a2, b2, r2, eps, T, seed):
    np.random.seed(seed)
    h1 = np.zeros(8, np.int64); h2 = np.zeros(8, np.int64)  # own histories, most recent first
    for i in range(8):
        h1[i] = 1; h2[i] = 1
    c1 = 0.0; c2 = 0.0
    for t in range(T):
        i1 = 0
        for i in range(a1):
            i1 |= h1[i] << i
        for j in range(b1):
            i1 |= h2[j] << (a1 + j)
        i2 = 0
        for i in range(a2):
            i2 |= h2[i] << i
        for j in range(b2):
            i2 |= h1[j] << (a2 + j)
        x1 = (r1 >> np.uint64(i1)) & np.uint64(1); x2 = (r2 >> np.uint64(i2)) & np.uint64(1)
        m1 = int(x1); m2 = int(x2)
        if np.random.random() < eps:
            m1 = 1 - m1
        if np.random.random() < eps:
            m2 = 1 - m2
        for i in range(7, 0, -1):
            h1[i] = h1[i - 1]; h2[i] = h2[i - 1]
        h1[0] = m1; h2[0] = m2
        c1 += m1; c2 += m2
    return c1 / T, c2 / T


rng = np.random.default_rng(7)
devs = []
for t in range(6):
    i, j = rng.integers(0, len(A3), 2)
    d = max(A3[i], B3[i], A3[j], B3[j], 1)
    p1, p2, c1, c2 = core2.pair_stats(d, A3[i], B3[i], R3[i], A3[j], B3[j], R3[j], 0.01, 1.0, 5.0, 1.0, 0)
    s1, s2 = simulate(d, A3[i], B3[i], np.uint64(R3[i]), A3[j], B3[j], np.uint64(R3[j]), 0.01, 10_000_000, 11 + t)
    devs.append(max(abs(s1 - c1), abs(s2 - c2)))
put('sim_check', sci(max(devs), 1))
rng2 = np.random.default_rng(3); devs64 = []
for t in range(3):
    r1 = np.uint64(int(rng2.integers(0, 2 ** 63)) | (1 << 63)); r2 = np.uint64(int(rng2.integers(0, 2 ** 63)) | (1 << 63))
    p1, p2, c1, c2 = core2.pair_stats(3, 3, 3, r1, 3, 3, r2, 0.01, 1.0, 5.0, 1.0, 0)
    s1, s2 = simulate(3, 3, 3, r1, 3, 3, r2, 0.01, 10_000_000, 100 + t)
    devs64.append(max(abs(s1 - c1), abs(s2 - c2)))
put('sim64_check', sci(max(devs64), 1))
# GTH versus dense solve on the U3 baseline process (local kernel)
Ks, _ = U3m.kernels(np.arange(len(A3)), 3)
rho = U3m.rho_matrix(P, U3m.cost_vec(0.0, 'bits'), 50, 1.0, 0, 0.1)
T = Ks['L'] * rho
phi = U3m.stationary(Ks['L'], rho)
Q = T - np.diag(T.sum(1)); Aq = Q.T.copy(); Aq[-1, :] = 1.0; rhs = np.zeros(len(phi)); rhs[-1] = 1.0
phi2 = np.linalg.solve(Aq, rhs)
put('gth_check', sci(float(np.abs(phi - phi2).max()), 1))

with open(os.path.join(OUT, 'numbers.json'), 'w', encoding='utf8') as fh:
    json.dump(NUM, fh, indent=1)

summary_lines = [f'{k}: {v}' for k, v in NUM.items()]
with open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf8') as fh:
    fh.write('\n'.join(summary_lines) + '\n')

print(f"Wrote {len(NUM)} summary metrics and Tables S1-S8 to {OUT}/")
