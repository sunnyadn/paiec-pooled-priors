"""Camera-ready figures. One style for the set: a fixed 5.5 in canvas (the NeurIPS text width) with a 0.1 in safe margin, Arial
8 pt embedded as Type 42, one marker size, two line weights. Colours: blue Claude or its estimate, orange GPT, green Gemini, gray
no language model or the 50% guess, black reference or best case. Open markers mean only "before the training cutoff" (Fig 5)."""
import json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = os.path.dirname(os.path.abspath(__file__))   # writes the figure PDFs next to this file
BLUE, ORANGE, AQUA, INK, GRAY, GRID, SUB = '#2a78d6', '#eb6834', '#1baf7a', '#1b1b1b', '#8f8e89', '#e4e3df', '#55544f'
BLUE_T = '#79a9e6'   # interval tint of BLUE
RULE = '#c4c3be'     # group dividers and box borders, one step darker than the grid
W, FS, MS, LW, LW2 = 5.5, 8, 5.5, 1.25, 0.75
plt.rcParams.update({'font.family': 'Arial', 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'legend.fontsize': FS,
                     'legend.title_fontsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.edgecolor': GRAY, 'axes.linewidth': LW2, 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': INK,
                     'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.major.pad': 3, 'axes.labelpad': 4,
                     'legend.frameon': False})
X_SHARE = 'Share of the differences between systems explained'
X_ORDER = 'Given two systems, how often the higher-scoring one is picked (chance is 50%)'
Y_BRIER = 'Brier error\n(lower is better)'
LABEL_BOX = dict(facecolor='white', edgecolor='none', pad=0.6)   # keeps value labels readable over gridlines

def canvas(h, rects):   # rects in inches: (left, bottom, width, height)
    fig = plt.figure(figsize=(W, h))
    return fig, [fig.add_axes([l / W, b / h, w / W, hh / h]) for l, b, w, hh in rects]
def title(fig, x, y, text):   # panel titles: bold, at an absolute position in inches
    fig.text(x / W, y / fig.get_figheight(), text, fontweight='bold', color=INK, va='bottom')
def style(ax, grid='x'):
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=LW2); ax.set_axisbelow(True)
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=220); plt.close(fig)
def pct(ax, ticks): ax.set_xticks(ticks); ax.set_xticklabels([f'{t}%' for t in ticks])
def dot(ax, x, y, c, filled=True, ms=MS):
    ax.plot(x, y, 'o', ms=ms, mfc=c if filled else 'white', mec=c, mew=1.1, zorder=3)
def rows_axis(ax, labels, headers=(), top=None):
    """Row labels top to bottom. A header is a gray italic label that sits close above its group, under a thin rule.
    With top given, the rows are shifted so the first row is at top (to share one row pitch with a taller panel)."""
    ys, y = [], 0.0
    for lab in reversed(labels):
        if lab in headers: ys.append(y - 0.25); y += 0.8
        else: ys.append(y); y += 1.0
    ys = ys[::-1]
    if top is not None: ys = [v + top - ys[0] for v in ys]
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.set_ylim(-0.6, ys[0] + 0.6)
    for t, lab, yy in zip(ax.get_yticklabels(), labels, ys):
        if lab in headers:
            t.set_color(SUB); t.set_fontstyle('italic'); ax.axhline(yy + 0.5, color=RULE, lw=LW2, zorder=1)
    return ys

# Fig 1: share of a benchmark known in advance (Opus, 7 benchmarks with >= 25 systems)
K = [('MMLU-Pro', 34, 89, 74, 97), ('ikp (fact recall)', 134, 79, 73, 84), ('ThaiExam (HELM)', 39, 79, 69, 88), ('LegalBench', 27, 70, 50, 82),
     ('BBQ (HELM)', 71, 70, 48, 82), ('ICPC code selector', 35, 63, 34, 69), ('RealWebAgents', 26, 50, 33, 66)]
fig, (ax,) = canvas(2.1, [(1.35, 0.45, 3.2, 1.45)])
ys = rows_axis(ax, [k[0] for k in K])
for y, (b, n, k, lo, hi) in zip(ys, K):
    ax.plot([lo, hi], [y, y], color=BLUE_T, lw=LW + 0.25, solid_capstyle='butt', zorder=2)
    dot(ax, k, y, BLUE)
    ax.text(118, y, f'{n}', va='center', ha='right', color=SUB)
ax.text(118, ys[0] + 0.55, 'Systems', ha='right', va='bottom', color=SUB)
ax.set_xlim(0, 101); pct(ax, [0, 25, 50, 75, 100]); ax.set_xlabel(X_SHARE)
style(ax); save(fig, 'F1_known_share')

# Fig 2: method flowchart
fig = plt.figure(figsize=(W, 1.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-2, 102); ax.set_ylim(0, 35); ax.axis('off')
PAD = 0.6
def box(x, y, w, h, text='', fc='#f6f6f3', ec=RULE, head=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad={PAD},rounding_size=1.0', fc=fc, ec=ec, lw=LW2))
    if head:
        ax.text(x + 2, y + h - 1.6, head, ha='left', va='top', color=INK, fontweight='bold')
        ax.text(x + 2, y + h - 5.4, text, ha='left', va='top', color=INK, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=INK, linespacing=1.3)
    return (x - PAD, y - PAD, x + w + PAD, y + h + PAD)
def arrow(a, b):
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=SUB, lw=LW2 + 0.2, shrinkA=0, shrinkB=0, mutation_scale=8))
i1 = box(1, 20, 17, 11, 'Name, provider,\nrelease date')
i2 = box(1, 3, 17, 11, 'Sample questions\n(no results)')
lm = box(23, 11.5, 17, 11, 'Language model\n(Claude)', fc='#eaf2fc', ec=BLUE)
es = box(45, 11.5, 12.5, 11, 'Accuracy\nestimate', fc='#eaf2fc', ec=BLUE)
u1 = box(62.5, 20, 36.5, 11, 'Start from the estimate and update\nit after each graded answer', head='Use 1. Predict each answer')
u2 = box(62.5, 3, 36.5, 11, 'Compare it with the measured\naccuracy of many systems', head='Use 2. Measure what is known')
arrow((i1[2], 25.5), (lm[0], 20)); arrow((i2[2], 8.5), (lm[0], 14)); arrow((lm[2], 17), (es[0], 17))
arrow((es[2], 20), (u1[0], 25.5)); arrow((es[2], 14), (u2[0], 8.5))
save(fig, 'F0_method')

# Fig 3: how many graded answers the estimate is worth (RMSE of the accuracy estimate, Table 6)
fig, (p1, p2) = canvas(1.75, [(1.5, 1.05, 2.05, 0.42), (1.5, 0.4, 2.05, 0.42)])
for ax, ttl, ty, rows in [(p1, '(a) 24 competition benchmarks, 277 cases', 1.55, [('Guess 50%', .197, GRAY, ''), ('Language model estimate', .168, BLUE, '4')]),
                          (p2, '(b) 44 new benchmarks, 400 cases', 0.9, [('Guess 50%', .247, GRAY, ''), ('Language model estimate', .133, BLUE, '8')])]:
    ys = rows_axis(ax, [r[0] for r in rows])
    for y, (lab, v, c, n) in zip(ys, rows):
        ax.barh(y, v, color=c, height=0.62, zorder=2)
        ax.text(v + 0.005, y, f'{v:.2f}', va='center', color=INK, bbox=LABEL_BOX, zorder=4)
        if n: ax.text(0.315, y, f'Same error as {n} graded answers', va='center', color=SUB)
    ax.set_xlim(0, 0.3); ax.set_xticks([0, 0.1, 0.2, 0.3]); style(ax)
    title(fig, 0.1, ty, ttl)
p1.set_xticklabels([])
p2.set_xlabel('Error of the accuracy estimate (RMSE, lower is better)')
save(fig, 'T1_worth')

# Fig 4: ordering of systems. (a) 357 cases -> 4,181 system pairs; (b) 666 cases (a superset of a) -> 15,025 system pairs
HDR = 'No language model'
def ladder(ax, rows):
    ys = rows_axis(ax, [r[0] for r in rows], headers=(HDR,))
    for y, (lab, val, c) in zip(ys, rows):
        if val is None: continue
        dot(ax, 100 * val, y, c); ax.text(100 * val + 2.5, y, f'{100 * val:.1f}%', va='center', color=INK, bbox=LABEL_BOX, zorder=4)
    ax.set_xlim(50, 100); pct(ax, [50, 75, 100]); style(ax)
    return ys
RA = [('Claude Opus 5.5', .796, BLUE), ('GPT-6.2 Sol', .773, ORANGE), ('Gemini 4 Carbon', .765, AQUA), (HDR, None, None), ('Release date', .644, GRAY)]
RB = [('Full description', .820, BLUE), ('Name only', .817, BLUE), ('Provider and date', .757, BLUE), ('Release date only', .652, BLUE),
      (HDR, None, None), ('Name features (fitted)', .744, GRAY), ('Release date', .637, GRAY)]
PITCH = 1.4 / 6.75   # inches per row unit, from panel (b): its rows span 5.55 units plus 0.6 above and below
ha = (3.8 + 1.2) * PITCH   # panel (a): same pitch, top-aligned with (b), so its axis is shorter
fig, (v, a) = canvas(2.2, [(1.1, 0.5 + 1.4 - ha, 1.35, ha), (3.85, 0.5, 1.35, 1.4)])
ladder(v, RA); ladder(a, RB)
title(fig, 0.1, 2.0, '(a) Three models, 4,181 pairs of systems'); title(fig, 2.5, 2.0, '(b) Inputs to Claude Opus 5.5, 15,025 pairs of systems')
fig.text(0.5, 0.12 / 2.2, X_ORDER, ha='center', color=SUB)
save(fig, 'F2_ordering')

# Fig 5: before and after the training cutoff (Epoch's table, the same cells in every row; benchmark-weighted)
E = [('Claude Opus 5.5', .832, .729, BLUE), ('GPT-6.2 Sol', .768, .717, ORANGE), (HDR, None, None, None),
     ('Name features (fitted)', .777, .699, GRAY), ('Release date', .672, .647, GRAY), ('Reference', None, None, None),
     ('Other benchmark scores', .763, .826, INK)]
fig, (b,) = canvas(2.3, [(1.35, 0.45, 2.75, 1.5)])
ys = rows_axis(b, [e[0] for e in E], headers=(HDR, 'Reference'))
for y, (lab, pre, post, c) in zip(ys, E):
    if pre is None: continue
    b.plot([100 * pre, 100 * post], [y, y], color=c, lw=LW, zorder=2)
    dot(b, 100 * pre, y, c, filled=False); dot(b, 100 * post, y, c, filled=True)
    b.text(112, y, f'{100 * pre:.1f}', va='center', ha='right', color=INK); b.text(114.5, y, '→', va='center', ha='center', color=SUB)
    b.text(117, y, f'{100 * post:.1f}', va='center', ha='left', color=INK)
b.text(114.5, ys[0] + 0.55, 'Before → after (%)', va='bottom', ha='center', color=SUB)
b.set_xlim(50, 100); pct(b, [50, 75, 100]); style(b)
b.plot([], [], 'o', ms=MS, mfc='white', mec=SUB, mew=1.1, label='Before the cutoff'); b.plot([], [], 'o', ms=MS, mfc=SUB, mec=SUB, label='After the training cutoff (June 2026)')
b.legend(loc='lower center', bbox_to_anchor=(0.5, 1.07), ncol=2, handletextpad=0.3, columnspacing=1.5, borderaxespad=0)
b.set_xlabel(X_ORDER)
save(fig, 'F3_cutoff')

# Fig 6: the competition predictor. (a) error by graded answers seen, 44 additional benchmarks; (b) hidden benchmarks, before any answer
fig, (g, h) = canvas(2.15, [(0.75, 0.45, 2.0, 1.4), (3.25, 0.45, 2.1, 1.4)])
B = [0, 1, 3, 7, 15, 31]; x = list(range(len(B)))
no = [0.2500, 0.2353, 0.2174, 0.2048, 0.1936, 0.1878]; lm = [0.2018, 0.2039, 0.2012, 0.1983, 0.1919, 0.1873]; tr = [0.1883, 0.1952, 0.1971, 0.1964, 0.1915, 0.1873]
g.plot(x, no, color=GRAY, lw=LW, marker='s', ms=MS - 2, label='Start from 50%')
g.plot(x, lm, color=BLUE, lw=LW, marker='o', ms=MS - 1.5, label='Start from the estimate')
g.plot(x, tr, color=INK, lw=LW2, ls='--', label='Start from the true accuracy')
g.set_xticks(x); g.set_xticklabels(B); g.set_xlim(-0.3, len(B) - 0.7); g.set_ylim(0.18, 0.27); g.set_yticks([0.18, 0.20, 0.22, 0.24, 0.26])
g.set_yticklabels([f'{t:.2f}' for t in g.get_yticks()])
g.set_xlabel('Graded answers seen so far (log spacing)'); g.set_ylabel(Y_BRIER); g.tick_params(axis='y', colors=SUB); style(g, grid='y')
g.legend(loc='upper right', handlelength=1.8, borderaxespad=0, labelspacing=0.25)
b0 = sorted(json.load(open(f'{OUT}/fig_hidden_b0.json'))); nb = sum(v < 0.25 for v in b0); xs = list(range(1, len(b0) + 1))
h.axhline(0.25, color=GRAY, lw=LW2, zorder=1)
h.text(1, 0.258, 'Guess 50% for every question', color=SUB, va='bottom')
h.plot(xs, b0, 'o', ms=MS - 2.5, color=BLUE, zorder=3)
h.text(1, 0.36, f'{nb} of {len(b0)} cases below the line', color=SUB)
h.set_xlim(0, len(b0) + 1); h.set_ylim(0, 0.40); h.set_xticks([]); h.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
h.set_yticklabels([f'{t:.2f}' for t in h.get_yticks()])
h.set_xlabel(f'{len(b0)} cases, sorted by error'); h.set_ylabel(Y_BRIER); h.tick_params(axis='y', colors=SUB); style(h, grid='y')
title(fig, 0.1, 1.95, '(a) 44 new benchmarks, simulated'); title(fig, 2.85, 1.95, '(b) Hidden competition benchmarks')
save(fig, 'F4_gap')

# Appendix: systems versus questions, three language models (benchmark order as in Fig 1)
S = [('MMLU-Pro', (91, 42), (73, 23), (97, 34)), ('ikp (fact recall)', (82, 84), (71, 79), (72, 88)), ('ThaiExam (HELM)', (84, 7), (81, 0), (77, 5)),
     ('BBQ (HELM)', (73, 9), (53, 0), (54, 2)), ('ICPC code selector', (69, 33), (72, 18), (73, 23))]
fig, axs = canvas(2.3, [(1.35, 0.5, 1.15, 1.25), (2.75, 0.5, 1.15, 1.25), (4.15, 0.5, 1.15, 1.25)])
for j, (ax, name, c) in enumerate(zip(axs, ['Claude Opus 5.5', 'GPT-6.2 Sol', 'Gemini 4 Carbon'], [BLUE, ORANGE, AQUA])):
    ys = rows_axis(ax, [r[0] for r in S])
    for y, row in zip(ys, S):
        sy, it = row[1 + j]
        dy = 0.13 if abs(sy - it) < 4 else 0   # only the one near-coincident pair is nudged apart
        ax.plot([it, sy], [y + dy, y - dy], color=c, lw=LW, zorder=2)
        dot(ax, sy, y - dy, c)
        ax.plot(it, y + dy, 'D', ms=MS - 0.5, color=c, mec=c, zorder=4)
    ax.set_xlim(-8, 108); pct(ax, [0, 50, 100]); style(ax)
    title(fig, [1.35, 2.75, 4.15][j], 1.83, name)
    if j: ax.set_yticklabels([])
axs[0].plot([], [], 'o', ms=MS, color=SUB, label='Which system is stronger'); axs[0].plot([], [], 'D', ms=MS - 0.5, color=SUB, label='Which question is harder')
fig.legend(loc='lower center', bbox_to_anchor=((1.35 + 5.3) / 2 / W, 2.02 / 2.3), ncol=2, handletextpad=0.3, columnspacing=1.5, borderaxespad=0)
fig.text((1.35 + 5.3) / 2 / W, 0.12 / 2.3, 'Share of the differences explained, between systems or between questions', ha='center', color=SUB)
save(fig, 'F5_systems_questions')
print('ok')
