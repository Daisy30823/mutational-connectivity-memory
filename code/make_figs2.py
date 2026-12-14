"""Generate main figures (Figs. 1-4) and supplementary figures (Figs. S1-S8) from stored outputs.
Usage: python code/make_figs2.py [RESDIR] [OUTDIR] [Fig1 ...]"""
import sys, os, json, glob, math
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figs'
os.makedirs(OUT, exist_ok=True)
mpl.rcParams.update({
    'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
})


def panel_letter(ax, l, case='upper'):
    ax.text(-0.18, 1.06, l, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


KC = {'L': '#c0392b', 'LR': '#e69f00', 'GL': '#0072b2', 'A': '#56b4e9', 'U': '#5a5a5a'}
KN = {'L': 'Local (L)', 'LR': 'Local reversible (LR)', 'GL': 'Global, local prior (GL)', 'A': 'Global, architecture prior (A)',
      'U': 'Global, uniform (U)'}
C_WSLS = '#1f6fb4'; C_22 = '#d9822b'; C_GREY = '#8c8c8c'; C_NEU = '#2ca02c'


def check(fig, name):
    r = fig.canvas.get_renderer()
    texts = [(t, t.get_window_extent(r)) for t in fig.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]
    ov = []
    for i, (a, ba) in enumerate(texts):
        for b, bb in texts[i + 1:]:
            if ba.overlaps(bb):
                ov.append((a.get_text()[:25], b.get_text()[:25]))
    fb = fig.bbox
    outside = [t.get_text()[:25] for t, bt in texts if bt.x0 < fb.x0 - 1 or bt.x1 > fb.x1 + 1 or bt.y0 < fb.y0 - 1 or bt.y1 > fb.y1 + 1]
    print(name, 'overlaps:', ov, 'outside:', outside)


def save(fig, name):
    fig.canvas.draw()
    check(fig, name)
    fig.savefig(os.path.join(OUT, name + '.pdf')); fig.savefig(os.path.join(OUT, name + '.png'), dpi=300)
    plt.close(fig)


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


def neutral_k(K, m, kap, N=50, beta=1.0):
    th = math.exp(-beta * (N - 1) * kap)
    ar = [(s, p) for s in range(m + 1) for p in range(m + 1) if s + p <= K]
    w = np.array([th ** (s + p) for s, p in ar]); w /= w.sum()
    return float(sum(wi * (s + p) for wi, (s, p) in zip(w, ar)))


def load_kmc_summary(res_dir):
    rows = []
    for fn in sorted(glob.glob(os.path.join(res_dir, 'kmc', '*.json'))):
        with open(fn, encoding='utf8') as fh:
            dd = json.load(fh)
        rows.append(dict(name=dd['cfg']['name'].rsplit('_r', 1)[0], coop=dd['coop'], k=dd['kmean']))
    df = pd.DataFrame(rows)
    out = []
    for nm, q in df.groupby('name'):
        se = q.coop.std(ddof=1) / math.sqrt(len(q)) if len(q) > 1 else float('nan')
        kse = q.k.std(ddof=1) / math.sqrt(len(q)) if len(q) > 1 else float('nan')
        out.append(dict(name=nm, n=len(q), coop=q.coop.mean(), se=se, k=q.k.mean(), kse=kse))
    return pd.DataFrame(out).set_index('name')


m_rows = []
for _fn in sorted(glob.glob(os.path.join(RES, 'u3', 'main_e*.json'))):
    with open(_fn, encoding='utf8') as _fh:
        m_rows.extend(json.load(_fh))
M = pd.DataFrame(m_rows)
KMS = load_kmc_summary(RES)


# Fig 1: model
def fig1():
    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 0.95], wspace=0.18, left=0.03, right=0.99, bottom=0.02, top=0.92)
    # A genotype tables
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')

    ax.text(0.2, 9.0, 'WSLS, $(s,p)=(1,1)$', fontsize=7)
    hist = ['DD', 'CD', 'DC', 'CC']; act = ['C', 'D', 'D', 'C']
    for i, (h, a) in enumerate(zip(hist, act)):
        y = 7.9 - i * 0.85
        ax.add_patch(Rectangle((0.4, y - 0.35), 1.6, 0.7, fc='#f2f2f2', ec='#999999', lw=0.5))
        ax.add_patch(Rectangle((2.0, y - 0.35), 0.9, 0.7, fc='#dbe9f6' if a == 'C' else '#fbe3d6', ec='#999999', lw=0.5))
        ax.text(1.2, y, h, ha='center', va='center', fontsize=6); ax.text(2.45, y, a, ha='center', va='center', fontsize=6)
    ax.text(1.2, 8.6, 'own, partner', ha='center', fontsize=6, color='#555555')
    ax.text(0.2, 3.7, 'Addition of one partner bit:', fontsize=7)
    ax.text(0.2, 3.0, '$(1,2)$ table, 8 entries, same behaviour', fontsize=6, color='#555555')
    for i in range(8):
        x = 0.4 + i * 1.0
        a = act[i % 4]
        ax.add_patch(Rectangle((x, 1.7), 0.9, 0.7, fc='#dbe9f6' if a == 'C' else '#fbe3d6', ec='#999999', lw=0.5))
        ax.text(x + 0.45, 2.05, a, ha='center', va='center', fontsize=6)
    ax.text(0.4, 1.05, 'older partner move ignored', fontsize=6, color='#555555')
    ax.text(5.4, 7.0, 'cost $\\kappa$ per bit\n$k=s+p$', fontsize=7, va='center')
    # B operators and architecture lattice
    ax = fig.add_subplot(gs[1]); ax.set_xlim(-0.8, 6.3); ax.set_ylim(-0.9, 4.0); ax.set_aspect('equal'); ax.axis('off')
    for s in range(4):
        for p in range(4):
            fc = 'white'; ec = '#999999'
            if (s, p) == (1, 1):
                fc = '#dbe9f6'; ec = C_WSLS
            if (s, p) == (2, 2):
                fc = '#fbe8d3'; ec = C_22
            ax.add_patch(Rectangle((p - 0.32, s - 0.32), 0.64, 0.64, fc=fc, ec=ec, lw=0.8))
            ax.text(p, s, f'{s},{p}', ha='center', va='center', fontsize=6)
    ax.text(-0.62, 1.5, 'own memory $s$', rotation=90, ha='center', va='center', fontsize=7)
    ax.text(1.5, -0.72, 'partner memory $p$', ha='center', va='center', fontsize=7)
    arr = dict(arrowstyle='-|>', mutation_scale=7, lw=0.8)
    ax.add_patch(FancyArrowPatch((1.34, 1.0), (1.66, 1.0), color='#333333', **arr))
    ax.add_patch(FancyArrowPatch((1.0, 1.34), (1.0, 1.66), color='#333333', **arr))
    ax.add_patch(FancyArrowPatch((2.66, 2.0), (2.34, 2.0), color='#888888', linestyle='--', **arr))
    x0 = 3.75
    ax.add_patch(FancyArrowPatch((x0, 3.0), (x0 + 0.35, 3.0), color='#333333', **arr)); ax.text(x0 + 0.5, 3.0, 'add a bit\n(duplicate table)', fontsize=6, va='center')
    ax.add_patch(FancyArrowPatch((x0 + 0.35, 2.1), (x0, 2.1), color='#888888', linestyle='--', **arr)); ax.text(x0 + 0.5, 2.1, 'delete oldest bit', fontsize=6, va='center', color='#666666')
    ax.text(x0, 1.3, 'point mutation:\nflip one entry', fontsize=6, va='center')
    ax.add_patch(Rectangle((x0, 0.15), 0.3, 0.3, fc='#dbe9f6', ec=C_WSLS, lw=0.8)); ax.text(x0 + 0.45, 0.3, 'WSLS partner', fontsize=6, va='center', color=C_WSLS)
    ax.add_patch(Rectangle((x0, -0.4), 0.3, 0.3, fc='#fbe8d3', ec=C_22, lw=0.8)); ax.text(x0 + 0.45, -0.25, '(2,2) partners', fontsize=6, va='center', color=C_22)
    # C kernels
    ax = fig.add_subplot(gs[2]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')

    rowsC = [('L', 'local: point, add, delete (keeps\none half of the table)'),
             ('LR', 'local; deletion only of an ignored\nbit (inverse of addition)'),
             ('GL', 'global: mutant drawn from the\nneutral distribution of L'),
             ('A', 'global: L architecture weights,\nuniform within architecture'),
             ('U', 'global: uniform over genotypes')]
    for i, (k, t) in enumerate(rowsC):
        y = 8.6 - i * 1.85
        ax.add_patch(FancyBboxPatch((0.1, y - 0.45), 1.5, 0.9, boxstyle='round,pad=0.05', fc=KC[k], ec='none'))
        ax.text(0.85, y, k, ha='center', va='center', fontsize=7, color='white', fontweight='bold')
        ax.text(2.0, y, t, va='center', fontsize=6)
    for a_, l, t in zip(fig.axes, 'ABC', ['Genotype: memory and rule table', 'Architectures and mutation operators', 'Five mutation kernels']):
        x0 = a_.get_position().x0
        fig.text(x0, 0.95, l, fontweight='bold', fontsize=9, va='bottom', ha='left')
        fig.text(x0 + 0.022, 0.95, t, fontsize=8, va='bottom', ha='left')
    save(fig, 'Fig1')


# Fig 2: census
def fig2():
    cen = []
    for fn in sorted(glob.glob(os.path.join(RES, 'census', 'census_e*_b*.npz'))):
        e = float(fn.split('_e')[1].split('_b')[0]); b = float(fn.split('_b')[1][:-4]); z = np.load(fn)
        cen.append((e, b, z))
    import core2
    A4, B4, R4 = core2.enumerate_universe(4)
    EPSs = sorted({c[0] for c in cen}); BCs = sorted({c[1] for c in cen})
    tab = {}
    for e, b, z in cen:
        ix = z['idx']; full = z['nash'] & (z['scl'] >= 0.99)
        a = A4[ix]; bb = B4[ix]
        tab[(e, b)] = (int((full & (a == 1) & (bb == 1)).sum()), int((full & (a == 2) & (bb == 2)).sum()))
    with open(os.path.join(RES, 'census', 'kappa_star.json'), encoding='utf8') as fh:
        KS = pd.DataFrame(json.load(fh))
    fig = plt.figure(figsize=(7.0, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.5, left=0.075, right=0.975, bottom=0.17, top=0.88)
    ax = fig.add_subplot(gs[0])
    Mt = np.array([[sum(tab[(e, b)]) for b in BCs] for e in EPSs], float)
    ax.imshow(Mt, cmap='Blues', vmin=0, vmax=20, aspect='auto')
    for i, e in enumerate(EPSs):
        for j, b in enumerate(BCs):
            n1, n2 = tab[(e, b)]
            ax.text(j, i, f'{n1}+{n2}' if n1 + n2 > 0 else '0', ha='center', va='center', fontsize=6,
                    color='white' if n1 + n2 > 12 else 'black')
    ax.set_xticks(range(len(BCs))); ax.set_xticklabels([f'{b:g}' for b in BCs])
    ax.set_yticks(range(len(EPSs))); ax.set_yticklabels([f'{e:g}' for e in EPSs])
    ax.set_xlabel('Benefit-to-cost ratio $b/c$'); ax.set_ylabel(r'Error rate $\varepsilon$')
    ax.set_title('Partners in (1,1) + (2,2)', loc='left')
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    ax2 = fig.add_subplot(gs[1])
    ee = np.linspace(0, 0.215, 200)
    ax2.plot(ee, 1 + 1 / (1 - 2 * ee) ** 2, color=C_WSLS, lw=1.2)
    ax2.fill_between(ee, 1 + 1 / (1 - 2 * ee) ** 2, 9, color=C_WSLS, alpha=0.08, lw=0)
    for e in EPSs:
        for b in BCs:
            ax2.plot(e, b, 'o', ms=3.6, mfc=C_WSLS if tab[(e, b)][0] else 'white', mec=C_WSLS, mew=0.8)
    ax2.set_xlabel(r'Error rate $\varepsilon$'); ax2.set_ylabel('$b/c$'); ax2.set_ylim(1.2, 8.6); ax2.set_xlim(-0.01, 0.215)
    ax2.text(0.025, 6.6, 'WSLS is an equilibrium\nfilled: census', fontsize=6, color=C_WSLS)
    ax2.text(0.195, 3.45, r'$1+(1-2\varepsilon)^{-2}$', fontsize=6, color=C_WSLS, ha='right')
    ax2.set_title('Threshold for WSLS', loc='left')
    ax3 = fig.add_subplot(gs[2])
    sub = KS[KS.eps == 0.01]
    for j, b in enumerate([3.0, 5.0, 8.0]):
        q = sub[sub.bc == b]; w = q[q.r == 9]; o = q[q.r != 9].sort_values('kappa_star_bits')
        xs = j + np.linspace(-0.22, 0.22, len(o))
        ax3.scatter(xs, o.kappa_star_bits, s=9, color=C_22, zorder=3, lw=0)
        ax3.scatter([j], w.kappa_star_bits, s=22, marker='D', color=C_WSLS, zorder=4, lw=0)
    ax3.set_yscale('log'); ax3.set_xticks([0, 1, 2]); ax3.set_xticklabels(['3', '5', '8']); ax3.set_xlim(-0.5, 2.5)
    ax3.set_ylim(1e-6, 4)
    for kk_, ls in [(0.01, ':'), (0.05, '--')]:
        ax3.axhline(kk_, color=C_GREY, lw=0.7, ls=ls, zorder=1)
        ax3.text(-0.47, kk_ * 1.25, rf'$\kappa={kk_:g}$', fontsize=6, color=C_GREY, ha='left')
    ax3.set_xlabel(r'$b/c$ ($\varepsilon=0.01$)'); ax3.set_ylabel(r'Largest cost per bit, $\kappa^*$')
    ax3.scatter([], [], s=22, marker='D', color=C_WSLS, label='WSLS (1,1)'); ax3.scatter([], [], s=9, color=C_22, label='(2,2) partners')
    ax3.legend(loc='lower right', bbox_to_anchor=(1.02, 0.02), frameon=False, handletextpad=0.2)
    ax3.set_title('Equilibria with cost', loc='left')
    for a_, l in zip([ax, ax2, ax3], 'ABC'):
        panel_letter(a_, l, case='upper')
    save(fig, 'Fig2')


# Fig 3: kernels and cost
def fig3():
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 3, wspace=0.42, hspace=0.62, left=0.075, right=0.985, bottom=0.09, top=0.93)
    base = M[(M.eps == 0.01) & (M.bc == 5.0)]
    ax = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1])
    for kn in ('U', 'A', 'GL', 'LR', 'L'):
        q = base[(base.cost == 'bits') & (base.kernel == kn) & (base.kappa <= 0.2)].sort_values('kappa')
        lw = 1.6 if kn == 'L' else 1.1
        ax.plot(q.kappa, q.coop, '-o', ms=2.2, lw=lw, color=KC[kn], label=KN[kn], zorder=5 if kn == 'L' else 3)
        ax2.plot(q.kappa, q.kmean, '-o', ms=2.2, lw=lw, color=KC[kn], zorder=5 if kn == 'L' else 3)
    kk = np.linspace(0, 0.2, 200)
    ax2.plot(kk, [neutral_k(3, 3, x) for x in kk], color=C_NEU, lw=1.0, ls='--', zorder=6)
    ax2.annotate('drift prediction\n(Proposition 2)', xy=(0.022, 0.95), xytext=(0.085, 1.2), fontsize=6, color=C_NEU,
                 arrowprops=dict(arrowstyle='-', color=C_NEU, lw=0.6))
    ax.set_xlabel(r'Cost per bit $\kappa$'); ax.set_ylabel('Long-run cooperation'); ax.set_ylim(0, 1.02)
    ax.set_title('Same strategies, five kernels', loc='left')
    ax2.set_xlabel(r'Cost per bit $\kappa$'); ax2.set_ylabel('Mean memory bits'); ax2.set_ylim(0, 3.05)
    ax2.set_title('Complexity in U3', loc='left')
    axl = fig.add_subplot(gs[1, 0]); axl.axis('off')
    hk, lk = ax.get_legend_handles_labels()
    leg1 = axl.legend(hk[::-1], lk[::-1], loc='upper left', bbox_to_anchor=(-0.25, 1.08), frameon=False, fontsize=6, title='Mutation kernel', title_fontsize=7, alignment='left')
    axl.add_artist(leg1)
    # C cost models under L and U
    ax3 = fig.add_subplot(gs[0, 2])
    for cm, ls, mk in (('bits', '-', 'o'), ('active', '--', 's'), ('table', ':', '^')):
        for kn in ('L', 'U'):
            q = base[(base.cost == cm) & (base.kernel == kn) & (base.kappa <= 0.1)].sort_values('kappa')
            ax3.plot(q.kappa, q.coop, ls=ls, marker=mk, ms=2.2, lw=1.1, color=KC[kn])
    from matplotlib.lines import Line2D
    hl = [Line2D([], [], color='k', ls='-', marker='o', ms=2.2, lw=1, label='per bit'),
          Line2D([], [], color='k', ls='--', marker='s', ms=2.2, lw=1, label='per active bit'),
          Line2D([], [], color='k', ls=':', marker='^', ms=2.2, lw=1, label='per table entry')]
    axl.legend(handles=hl, loc='upper left', bbox_to_anchor=(-0.25, 0.36), frameon=False, fontsize=6, title='Cost model (C)', title_fontsize=7, alignment='left')
    ax3.text(0.002, 0.93, 'U', color=KC['U'], fontsize=7, fontweight='bold'); ax3.text(0.002, 0.45, 'L', color=KC['L'], fontsize=7, fontweight='bold')
    ax3.set_xlabel(r'Cost parameter $\kappa$'); ax3.set_ylabel('Long-run cooperation'); ax3.set_ylim(0, 1.02)
    ax3.set_title('Three cost models', loc='left')
    # D settings: L vs U and GL at kappa=0
    ax4 = fig.add_subplot(gs[1, 1])
    z0 = M[(M.cost == 'bits') & (M.kappa == 0)].pivot_table(index=['eps', 'bc'], columns='kernel', values='coop')
    for kn, mk in (('U', 'o'), ('GL', 's'), ('LR', '^')):
        ax4.scatter(z0[kn], z0['L'], s=12, marker=mk, color=KC[kn], label=KN[kn].split(' (')[0] if kn != 'LR' else 'Local reversible', lw=0)
    ax4.plot([0, 1], [0, 1], color=C_GREY, lw=0.7, ls='--')
    ax4.set_xlabel('Cooperation, other kernel'); ax4.set_ylabel('Cooperation, local kernel L')
    ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)
    ax4.legend(loc='upper left', frameon=False, fontsize=6, handletextpad=0.1)
    ax4.set_title('16 settings, $\\kappa=0$', loc='left')
    # E durations
    ax5 = fig.add_subplot(gs[1, 2])
    durs = []
    for kn in ('L', 'LR', 'U'):
        r = base[(base.cost == 'bits') & (base.kernel == kn) & (base.kappa == 0)].iloc[0]
        durs.append((kn, r.coopmass / r.coll_total, (1 - r.coopmass) / r.coll_total))
    x = np.arange(3)
    ax5.bar(x - 0.18, [d[1] for d in durs], 0.34, color=[KC[d[0]] for d in durs], label='cooperative')
    ax5.bar(x + 0.18, [d[2] for d in durs], 0.34, color='white', edgecolor=[KC[d[0]] for d in durs], hatch='////', lw=0.8, label='defective')
    ax5.set_xticks(x); ax5.set_xticklabels([d[0] for d in durs]); ax5.set_ylabel('Mean episode length\n(mutation events)')
    from matplotlib.patches import Patch
    ax5.legend(handles=[Patch(fc='#777777', label='cooperative'), Patch(fc='white', ec='#777777', hatch='////', label='defective')],
               frameon=False, fontsize=6, loc='upper left'); ax5.set_ylim(0, 560)
    ax5.set_title('Escape from defection is slow', loc='left')
    for a_, l in zip([ax, ax2, ax3, ax4, ax5], 'ABCDE'):
        panel_letter(a_, l, case='upper')
    save(fig, 'Fig3')


# Fig 4: architecture drift and open-ended chains
def fig4():
    uf = os.path.join(RES, 'u3', 'univ.json')
    rbf = os.path.join(RES, 'u3', 'robust.json')
    U = pd.DataFrame(json.load(open(uf, encoding='utf8'))) if os.path.exists(uf) else None
    RB = pd.DataFrame(json.load(open(rbf, encoding='utf8'))) if os.path.exists(rbf) else None
    fig = plt.figure(figsize=(7.0, 2.5))
    gs = fig.add_gridspec(1, 4, wspace=0.62, left=0.065, right=0.99, bottom=0.18, top=0.87)
    ax = fig.add_subplot(gs[0])
    Ks = np.arange(1, 7)
    ax.plot(Ks, [neutral_k(K, 3, 0.0) for K in Ks], color=C_NEU, lw=1.0, ls='--', zorder=2)
    if U is not None:
        for K in (1, 2, 3):
            q = U[(U.eps == 0.01) & (U.bc == 5.0) & (U.cost == 'bits') & (U.kernel == 'L') & (U.kappa == 0) & (U.K == K)]
            if len(q):
                ax.plot(K, q.kmean.iloc[0], 's', ms=4, color=KC['L'], mfc='white', zorder=4)
    for K in (3, 4, 5, 6):
        nm = f'box_K{K}_k0.0'
        if nm in KMS.index:
            ax.errorbar(K, KMS.loc[nm, 'k'], yerr=1.96 * KMS.loc[nm, 'kse'], fmt='o', ms=3.5, color=KC['L'], zorder=5, capsize=0)
    if 'tri_K4_k0.0' in KMS.index:
        ax.errorbar(4.15, KMS.loc['tri_K4_k0.0', 'k'], yerr=1.96 * KMS.loc['tri_K4_k0.0', 'kse'], fmt='D', ms=3.2, color='#7b3294', zorder=5)
        ax.plot(4.15, neutral_k(4, 4, 0.0), '_', ms=8, color=C_NEU)
    ax.set_xlabel('Memory cap $K$ ($s+p\\leq K$)'); ax.set_ylabel('Mean memory bits'); ax.set_ylim(0, 3.5)
    ax.set_title('Without cost', loc='left')
    ax.text(6.2, 0.95, 'open: exact\nfilled: KMC', fontsize=6, color=KC['L'], ha='right')
    ax.text(6.2, 0.35, 'diamond: unclipped', fontsize=6, color='#7b3294', ha='right')
    ax2 = fig.add_subplot(gs[1])
    kk = np.linspace(0, 0.1, 200)
    ax2.plot(kk, [neutral_k(6, 3, x) for x in kk], color=C_NEU, lw=1.0, ls='--')
    for kap in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1):
        nm = f'box_K6_k{kap}'
        if nm in KMS.index:
            ax2.errorbar(kap, KMS.loc[nm, 'k'], yerr=1.96 * KMS.loc[nm, 'kse'], fmt='o', ms=3.5, color=KC['L'])
    ax2.set_xlabel(r'Cost per bit $\kappa$'); ax2.set_ylabel('Mean memory bits'); ax2.set_ylim(0, 3.5)
    ax2.set_title('Cap $K=6$, with cost', loc='left')
    ax2.text(0.035, 2.2, 'drift\nprediction', fontsize=6, color=C_NEU)
    ax3 = fig.add_subplot(gs[2])
    x = np.logspace(-2, 1.3, 200)
    ax3.plot(x, [neutral_k(3, 3, xx / 50.0) for xx in x], color=C_NEU, lw=1.0, ls='--')
    if RB is not None:
        q = RB[(RB.eps == 0.01) & (RB.bc == 5.0) & (RB.kernel == 'L') & (RB.cost == 'bits') & (RB.kappa > 0)]
        for vn, mk, col in (('N', 'o', '#444444'), ('beta', '^', '#999999'), ('base', 's', KC['L'])):
            qq = q[q.variant == vn]
            xs = [p['N'] * p['beta'] * kp for p, kp in zip(qq.params, qq.kappa)]
            ax3.scatter(xs, qq.kmean, s=9, marker=mk, color=col, lw=0, label={'N': '$N$ varied', 'beta': r'$\beta$ varied', 'base': 'baseline'}[vn], zorder=4)
        ax3.legend(frameon=False, fontsize=6, loc='lower left', handletextpad=0.1)
    ax3.set_xscale('log'); ax3.set_xlabel(r'Scaled cost $N\beta\kappa$'); ax3.set_ylabel('Mean memory bits (U3)'); ax3.set_ylim(0, 2.3)
    ax3.set_title('Scaling with $N\\beta\\kappa$', loc='left')
    ax4 = fig.add_subplot(gs[3])
    for kap, col in ((0.0, KC['L']), (0.01, '#e7298a'), (0.02, '#999999')):
        xs, ys, es = [], [], []
        for K in (3, 4, 5, 6):
            nm = f'box_K{K}_k{kap}'
            if nm in KMS.index:
                xs.append(K); ys.append(KMS.loc[nm, 'coop']); es.append(1.96 * KMS.loc[nm, 'se'])
        ax4.errorbar(xs, ys, yerr=es, fmt='-o', ms=3, lw=1, color=col, label=rf'$\kappa={kap:g}$')
    if 'tri_K4_k0.0' in KMS.index:
        ax4.plot(4.15, KMS.loc['tri_K4_k0.0', 'coop'], 'D', ms=3.2, color='#7b3294')
    ax4.set_xlabel('Memory cap $K$'); ax4.set_ylabel('Long-run cooperation'); ax4.set_ylim(0, 0.7); ax4.set_xticks([3, 4, 5, 6])
    ax4.legend(frameon=False, fontsize=6, loc='upper left', handletextpad=0.2)
    ax4.set_title('Cooperation', loc='left')
    for a_, l in zip([ax, ax2, ax3, ax4], 'ABCD'):
        panel_letter(a_, l, case='upper')
    save(fig, 'Fig4')


# SI figures
def _grid(metric, cost, fname, ylab, kernels=('U', 'A', 'GL', 'LR', 'L'), kmax=0.3):
    E = [0.001, 0.01, 0.05, 0.1]; Bs = [2.0, 3.0, 5.0, 8.0]
    fig, axs = plt.subplots(4, 4, figsize=(7.0, 6.6), sharex=True, sharey=True)
    for i, e in enumerate(E):
        for j, b in enumerate(Bs):
            ax = axs[i, j]
            for kn in kernels:
                q = M[(M.eps == e) & (M.bc == b) & (M.cost == cost) & (M.kernel == kn) & (M.kappa <= kmax)].sort_values('kappa')
                ax.plot(q.kappa, q[metric], '-', lw=1.5 if kn == 'L' else 1.0, color=KC[kn], label=KN[kn])
            if i == 0:
                ax.set_title(f'$b/c={b:g}$', loc='center')
            if j == 3:
                ax.text(1.04, 0.5, rf'$\varepsilon={e:g}$', transform=ax.transAxes, rotation=270, va='center', fontsize=7)
            if i == 3:
                ax.set_xlabel(r'$\kappa$')
            if j == 0:
                ax.set_ylabel(ylab)
    axs[0, 0].legend(loc='upper left', bbox_to_anchor=(0.0, 1.55), ncol=5, frameon=False, fontsize=6)
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.07, top=0.9, wspace=0.08, hspace=0.12)
    save(fig, fname)


def figS1():
    _grid('coop', 'bits', 'FigS1', 'Cooperation')


def figS2():
    E = [0.001, 0.01, 0.05, 0.1]; Bs = [3.0, 5.0, 8.0]
    fig, axs = plt.subplots(3, 4, figsize=(7.0, 5.0), sharex=True, sharey=True)
    for j, e in enumerate(E):
        for i, b in enumerate(Bs):
            ax = axs[i, j]
            for cm, ls in (('bits', '-'), ('active', '--'), ('table', ':')):
                for kn in ('L', 'LR', 'U'):
                    q = M[(M.eps == e) & (M.bc == b) & (M.cost == cm) & (M.kernel == kn) & (M.kappa <= 0.1)].sort_values('kappa')
                    ax.plot(q.kappa, q.coop, ls=ls, lw=1.0, color=KC[kn])
            if i == 0:
                ax.set_title(rf'$\varepsilon={e:g}$')
            if j == 3:
                ax.text(1.04, 0.5, f'$b/c={b:g}$', transform=ax.transAxes, rotation=270, va='center', fontsize=7)
            if i == 2:
                ax.set_xlabel(r'$\kappa$')
            if j == 0:
                ax.set_ylabel('Cooperation')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=KC[k], lw=1.2, label=KN[k]) for k in ('L', 'LR', 'U')] + \
        [Line2D([], [], color='k', ls=ls, lw=1, label=l) for ls, l in (('-', 'per bit'), ('--', 'per active bit'), (':', 'per table entry'))]
    axs[0, 0].legend(handles=h, loc='upper left', bbox_to_anchor=(0.0, 1.55), ncol=6, frameon=False, fontsize=6)
    for ax in axs[-1]:
        ax.set_xticks([0, 0.05, 0.1]); ax.set_xticklabels(['0', '0.05', '0.1'])
    fig.subplots_adjust(left=0.08, right=0.95, bottom=0.09, top=0.88, wspace=0.08, hspace=0.12)
    save(fig, 'FigS2')


def figS3():
    with open(os.path.join(RES, 'u3', 'univ.json'), encoding='utf8') as fh:
        UV = pd.DataFrame(json.load(fh))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.35))
    ax = axs[0]
    z0 = M[(M.cost == 'bits') & (M.kappa == 0)].pivot_table(index=['eps', 'bc'], columns='kernel', values='coop')
    ks = ['L', 'LR', 'GL', 'A', 'U']
    im = ax.imshow(z0[ks].values.T, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    for i in range(len(z0)):
        for j, k in enumerate(ks):
            v = z0[k].values[i]
            ax.text(i, j, f'{v:.2f}'[1:], ha='center', va='center', fontsize=5, color='white' if v < 0.6 else 'black')
    ax.set_yticks(range(5)); ax.set_yticklabels(ks)
    ax.set_xticks(range(len(z0))); ax.set_xticklabels([f'{b:g}' for e, b in z0.index], fontsize=6)
    for gi, e in enumerate(sorted({e for e, b in z0.index})):
        ax.text(gi * 4 + 1.5, -0.6, rf'$\varepsilon={e:g}$', ha='center', va='bottom', fontsize=6)
        if gi:
            ax.axvline(gi * 4 - 0.5, color='white', lw=1.2)
    ax.set_xlabel('$b/c$')
    ax.set_title(r'Cooperation in U3, $\kappa=0$', loc='left', pad=14)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax = axs[1]
    q = UV[(UV.kappa == 0) & (UV.cost == 'bits') & (UV.eps == 0.01) & (UV.bc == 5.0)]
    w = 0.15
    for j, k in enumerate(ks):
        qq = q[q.kernel == k].sort_values('K')
        ax.bar(qq.K + (j - 2) * w, qq.coop, w, color=KC[k], label=KN[k])
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['U1', 'U2', 'U3']); ax.set_ylabel('Cooperation'); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(frameon=False, fontsize=5.5, loc='upper left', ncol=2)
    ax.set_title(r'Universes of increasing size ($\varepsilon=0.01$, $b/c=5$)', loc='left')
    for a_, l in zip(axs, 'AB'):
        panel_letter(a_, l, case='upper')
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.2, top=0.88)
    save(fig, 'FigS3')


def figS4():
    with open(os.path.join(RES, 'u3', 'fixed.json'), encoding='utf8') as fh:
        FX = pd.DataFrame(json.load(fh))
    p = FX.pivot_table(index=['eps', 'bc', 'arch'], columns='kernel', values='coop').reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    grp = {'01': 'reactive (0,p)', '02': 'reactive (0,p)', '03': 'reactive (0,p)', '10': 'own-only (s,0)', '20': 'own-only (s,0)',
           '30': 'own-only (s,0)', '11': '(1,1)', '12': '(1,2), (2,1)', '21': '(1,2), (2,1)'}
    gcol = {'reactive (0,p)': '#999999', 'own-only (s,0)': '#cccccc', '(1,1)': C_WSLS, '(1,2), (2,1)': '#7b3294'}
    p['grp'] = p.arch.map(grp)
    for gname, g in p.groupby('grp'):
        ax.scatter(g.uniform, g.hamming, s=14, color=gcol[gname], lw=0, label=gname)
    ax.plot([0, 1], [0, 1], ls='--', color=C_GREY, lw=0.7)
    ax.set_xlabel('Cooperation, uniform mutation'); ax.set_ylabel('Cooperation, point mutation (Hamming)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6, loc='upper left', handletextpad=0.1)
    ax.set_title('Fixed architectures, point mutation only', loc='left')
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.14, top=0.9)
    save(fig, 'FigS4')


def figS5():
    rows = []
    for fn in sorted(glob.glob(os.path.join(RES, 'kmc', '*.json'))):
        with open(fn, encoding='utf8') as fh:
            d = json.load(fh)
        rows.append((d['cfg']['name'], d))
    sel = {'box_K6_k0.0': '#c0392b', 'box_K6_k0.01': '#e7298a', 'box_K6_k0.02': '#999999'}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 4.6), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1]))
    for nm, d in rows:
        base_ = nm.rsplit('_r', 1)[0]
        if base_ in sel:
            bc_ = np.array(d['batch_coop'])
            axs[0].plot(np.arange(1, len(bc_) + 1), bc_, lw=0.7, color=sel[base_], alpha=0.8)
    for k, c in sel.items():
        axs[0].plot([], [], color=c, label=k.replace('box_K6_k', r'$K=6$, $\kappa=$'))
    axs[0].set_xlabel('Batch (5% of chain)'); axs[0].set_ylabel('Batch-mean cooperation')
    axs[0].legend(frameon=False, fontsize=6, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0)); axs[0].set_ylim(0.15, 0.7)

    ks = KMS.sort_values('coop')
    axs[1].errorbar(ks.coop, np.arange(len(ks)), xerr=1.96 * ks.se, fmt='o', ms=2.5, color='#444444', lw=0.8)
    axs[1].set_yticks(np.arange(len(ks))); axs[1].set_yticklabels([kmc_label(i_).replace('kappa', '\u03ba').replace('eps', '\u03b5') for i_ in ks.index], fontsize=5)
    axs[1].set_xlabel('Cooperation (mean, 95% CI)'); axs[1].set_title('All KMC settings', loc='left')
    for a_, l in zip(axs, 'AB'):
        panel_letter(a_, l, case='upper')
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.1, top=0.92)
    save(fig, 'FigS5')


def figS6():
    ib_rows = []
    for fn in sorted(glob.glob(os.path.join(RES, 'ibs', '*.json'))):
        with open(fn, encoding='utf8') as fh:
            ib_rows.append(json.load(fh))
    IB = pd.DataFrame(ib_rows)
    with open(os.path.join(RES, 'u3', 'univ.json'), encoding='utf8') as fh:
        UV = pd.DataFrame(json.load(fh))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=0.4))
    for ax, (kern, K, kk_) in zip(axs, (('local', 3, 'L'), ('uniform', 3, 'U'), ('local', 2, 'L'))):
        q = IB[(IB.kernel == kern) & (IB.K == K)]
        kaps = sorted(q.kappa.unique())
        MUC = {1e-4: '#1b9e77', 1e-3: '#7570b3', 1e-2: '#e7298a'}; MUO = {1e-4: -1, 1e-3: 0, 1e-2: 1}
        span = max(kaps) - min(kaps)
        for mu in sorted(q.mu.unique()):
            qq = q[np.isclose(q.mu, mu)]
            g = qq.groupby('kappa').coop.agg(['mean', 'std', 'count'])
            mk = min(MUC, key=lambda m: abs(m - mu))
            ax.errorbar(g.index + MUO[mk] * 0.025 * span, g['mean'], yerr=1.96 * g['std'] / np.sqrt(g['count']), fmt='o', ms=3,
                        label=rf'$\mu=10^{{{int(round(math.log10(mu)))}}}$', color=MUC[mk])
        ex = UV[(UV.eps == 0.01) & (UV.bc == 5.0) & (UV.cost == 'bits') & (UV.kernel == kk_) & (UV.K == K)].sort_values('kappa')
        ex = ex[ex.kappa <= max(kaps) + 1e-9]
        ax.plot(ex.kappa, ex.coop, '-', color='k', lw=1.0, label='exact, $\\mu\\to0$')
        ax.set_title(f"{'Local' if kern == 'local' else 'Uniform'} kernel, $K={K}$", loc='left')
        ax.set_xlabel(r'$\kappa$'); ax.set_ylabel('Cooperation'); ax.set_ylim(0, 1)
    axs[0].legend(frameon=False, fontsize=6)
    for a_, l in zip(axs, 'ABC'):
        panel_letter(a_, l, case='upper')
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.88)
    save(fig, 'FigS6')


def figS7():
    with open(os.path.join(RES, 'u3', 'discount.json'), encoding='utf8') as fh:
        DS = pd.DataFrame(json.load(fh))
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.25))
    IN = {0: 'all-C history', 1: 'all-D history', 2: 'uniform history'}
    for i, b in enumerate((3.0, 5.0)):
        for j, init in enumerate((0, 1, 2)):
            ax = axs[i, j]
            for k in ('L', 'LR', 'GL', 'U'):
                q = DS[(DS.bc == b) & (DS.init == init) & (DS.kernel == k) & (DS.kappa == 0)].sort_values('delta')
                ax.plot(q.delta, q.coop, '-o', ms=2.5, lw=1.0, color=KC[k], label=KN[k])
            ax.set_title(f'$b/c={b:g}$, {IN[init]}', loc='left')
            if i == 1:
                ax.set_xlabel(r'Continuation probability $\delta$')
            if j == 0:
                ax.set_ylabel(r'Cooperation ($\kappa=0$)')
    axs[0, 0].legend(frameon=False, fontsize=6, loc='upper left')
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.11, top=0.93)
    save(fig, 'FigS7')


def figS8():
    with open(os.path.join(RES, 'u3', 'robust.json'), encoding='utf8') as fh:
        RB = pd.DataFrame(json.load(fh))
    RB['lab'] = [v if v == 'base' else (f"N={p['N']}" if v == 'N' else (f"beta={p['beta']:g}" if v == 'beta' else
                 (f"Moran w={p['w']:g}" if v == 'moran' else 'u=' + '/'.join(f'{x:g}' for x in p['u'])))) for v, p in zip(RB.variant, RB.params)]
    settings = [(0.01, 5.0), (0.05, 3.0), (0.01, 3.0)]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.4), sharey=True)
    labs = list(dict.fromkeys(RB.lab))
    for ax, (e, b) in zip(axs, settings):
        q = RB[(RB.eps == e) & (RB.bc == b) & (RB.cost == 'bits') & (RB.kappa == 0)]
        for k, mk in (('L', 'o'), ('LR', '^'), ('GL', 's'), ('U', 'D')):
            qq = q[q.kernel == k].set_index('lab').reindex(labs)
            ax.scatter(qq.coop, np.arange(len(labs)), s=12, marker=mk, color=KC[k], label=KN[k], lw=0)
        ax.set_title(rf'$\varepsilon={e:g}$, $b/c={b:g}$', loc='left'); ax.set_xlim(0, 1); ax.set_xlabel(r'Cooperation ($\kappa=0$)')
    axs[0].set_yticks(np.arange(len(labs))); axs[0].set_yticklabels(labs, fontsize=6); axs[0].invert_yaxis()
    for ax in axs:
        ax.set_xticks([0, 0.5, 1.0]); ax.set_xlim(-0.03, 1.03)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=6, bbox_to_anchor=(0.56, 1.0))
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.14, top=0.85, wspace=0.12)
    save(fig, 'FigS8')


ALL_FIGS = {
    'Fig1': fig1, 'Fig2': fig2, 'Fig3': fig3, 'Fig4': fig4,
    'FigS1': figS1, 'FigS2': figS2, 'FigS3': figS3, 'FigS4': figS4,
    'FigS5': figS5, 'FigS6': figS6, 'FigS7': figS7, 'FigS8': figS8,
}

if __name__ == '__main__':
    targets = sys.argv[3:] if len(sys.argv) > 3 else list(ALL_FIGS)
    for name in targets:
        ALL_FIGS[name]()
