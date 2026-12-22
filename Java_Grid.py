import csv
import os
from fractions import Fraction
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np

BUSES = ["Suralaya", "Cilegon", "Kembangan", "Gandul", "Cibinong", "Cawang",
         "Bekasi", "Muara Tawar", "Cibatu", "Cirata", "Saguling",
         "Bandung Selatan", "Mandirancan", "Ungaran", "Tanjung Jati",
         "Surabaya Barat", "Gresik", "Depok", "Tasikmalaya", "Pedan",
         "Kediri", "Paiton", "Grati"]
LINES = [
    (1, 2, "0.007008768"), (1, 4, "0.062576324"), (2, 5, "0.146925792"),
    (3, 4, "0.016928309"), (4, 5, "0.01197501"), (4, 18, "0.006669298"),
    (5, 7, "0.0426754"), (5, 8, "0.059678"), (5, 11, "0.04599504"),
    (6, 7, "0.01896184"), (6, 8, "0.054048"), (8, 9, "0.027112954"),
    (9, 10, "0.026324191"), (10, 11, "0.014168458"), (11, 12, "0.0219024"),
    (12, 13, "0.0671659"), (13, 14, "0.12949"), (14, 15, "0.15140736"),
    (14, 16, "0.1517848"), (14, 20, "0.0868146"), (15, 16, "0.360662304"),
    (16, 17, "0.0133994"), (16, 23, "0.044596656"), (18, 19, "0.157248"),
    (19, 20, "0.171288"), (20, 21, "0.115128"), (21, 22, "0.115128"),
    (22, 23, "0.049624661")]
N = len(BUSES)
NORTH, SOUTH = LINES[16], LINES[23]


ID = os.environ.get("FIG_LANG", "id") != "en"
T = {"lost": "Pohon merentang hilang (%)" if ID else "Spanning trees lost (%)",
     "weighted": "Berbobot 1/X" if ID else "Weighted by 1/X",
     "unweighted": "Tak berbobot" if ID else "Unweighted",
     "first": "gangguan ke-1" if ID else "1st failure",
     "second": "gangguan ke-2" if ID else "2nd failure",
     "west": "Barat: {} gardu" if ID else "West: {} buses",
     "east": "Timur: {} gardu" if ID else "East: {} buses",
     "still": "Pasangan 2019 tetap memutus" if ID else "2019 pair still splits",
     "fixed": "Pasangan 2019 tidak memutus" if ID else "2019 pair no longer splits",
     "xnew": "Pohon merentang (kelipatan jaringan sekarang)" if ID
             else "Spanning trees (multiple of current grid)",
     "ynew": "Pasangan pemutus jaringan" if ID else "Pairs that split the grid"}


def determinant(matrix):
    M = [[Fraction(x) for x in row] for row in matrix]
    det = Fraction(1)
    for k in range(len(M)):
        p = next((i for i in range(k, len(M)) if M[i][k]), None)
        if p is None:
            return Fraction(0)
        if p != k:
            M[k], M[p] = M[p], M[k]
            det = -det
        det *= M[k][k]
        for i in range(k + 1, len(M)):
            f = M[i][k] / M[k][k]
            if f:
                M[i] = [a - f * b for a, b in zip(M[i], M[k])]
    return det


def laplacian(lines, n=N, weighted=False):
    L = [[Fraction(0)] * n for _ in range(n)]
    for u, v, x in lines:
        w = 1 / Fraction(x) if weighted else Fraction(1)
        u, v = u - 1, v - 1
        L[u][u] += w
        L[v][v] += w
        L[u][v] -= w
        L[v][u] -= w
    return L


def count_trees(lines, n=N, weighted=False):
    return determinant([r[1:] for r in laplacian(lines, n, weighted)[1:]])


def without(lines, *removed):
    return [e for e in lines if e not in removed]


def tree_loss(lines, line, n=N, weighted=False):
    return 1 - (count_trees(without(lines, line), n, weighted)
                / count_trees(lines, n, weighted))


def splitting_pairs(lines, n=N):
    safe = [e for e in lines if count_trees(without(lines, e), n)]
    return [p for p in combinations(safe, 2)
            if count_trees(without(lines, *p), n) == 0]


def component(lines, start):
    reached, stack = {start}, [start]
    while stack:
        u = stack.pop()
        for a, b, _ in lines:
            for p, q in ((a, b), (b, a)):
                if p == u and q not in reached:
                    reached.add(q)
                    stack.append(q)
    return reached


def connected(lines):
    return len(component(lines, 1)) == N


def all_new_lines():
    existing, total, result = {e[:2] for e in LINES}, count_trees(LINES), []
    ends = {3, 17}
    for u, v in combinations(sorted(set(range(1, N + 1)) - ends), 2):
        if (u, v) in existing:
            continue
        new = LINES + [(u, v, "1")]
        safe = [e for e in new if connected(without(new, e))]
        pairs = sum(not connected(without(new, *p)) for p in combinations(safe, 2))
        result.append((u, v, float(count_trees(new) / total), pairs,
                       connected(without(new, NORTH, SOUTH))))
    return sorted(result, key=lambda r: -r[2])


def name(e):
    return f"{BUSES[e[0] - 1]}–{BUSES[e[1] - 1]}"


POS = {1: (0.3, 6.8), 2: (0.3, 9.0), 3: (0.3, 4.4), 4: (1.6, 5.6),
       5: (2.6, 7.6), 6: (5.0, 9.4), 7: (3.4, 9.4), 8: (5.4, 7.8),
       9: (5.9, 6.7), 10: (4.8, 5.4), 11: (3.4, 4.6), 12: (5.2, 3.6),
       13: (7.2, 5.6), 14: (9.2, 5.6), 15: (10.2, 7.8), 16: (11.6, 5.6),
       17: (11.6, 8.6), 18: (1.6, 1.0), 19: (5.4, 1.0), 20: (9.2, 1.0),
       21: (10.4, 1.0), 22: (11.6, 1.0), 23: (11.9, 3.2)}

LABEL = {1: (-4, -1, "right"), 2: (0, 5, "center"), 3: (0, -9, "center"),
         4: (4, -3, "left"), 5: (-4, 1, "right"), 6: (0, 5, "center"),
         7: (0, 5, "center"), 8: (4, 0, "left"), 9: (4, -1, "left"),
         10: (-4, 1, "right"), 11: (-2, -9, "center"), 12: (0, -9, "center"),
         13: (0, 5, "center"), 14: (-1, 5, "center"), 15: (0, 5, "center"),
         16: (4, 0, "left"), 17: (0, 5, "center"), 18: (0, -9, "center"),
         19: (0, -9, "center"), 20: (0, -9, "center"), 21: (0, -9, "center"),
         22: (0, -9, "center"), 23: (4, -1, "left")}
INK, BLUE, RED = "#0b0b0b", "#2a78d6", "#d03b3b"


def set_font():
    have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    font = next((f for f in ("Times New Roman", "Liberation Serif") if f in have),
                "DejaVu Serif")
    plt.rcParams.update({"font.family": font, "font.size": 8})


def draw_grid(ax, style, node_color):
    for e in LINES:
        (x1, y1), (x2, y2) = POS[e[0]], POS[e[1]]
        ax.plot([x1, x2], [y1, y2], solid_capstyle="round", zorder=1, **style(e))
    for b, (x, y) in POS.items():
        ax.scatter(x, y, s=16, color=node_color(b), edgecolor="white",
                   linewidth=0.7, zorder=3)
        dx, dy, ha = LABEL[b]
        ax.annotate(BUSES[b - 1].replace("a B", "a\nB"), (x, y), xytext=(dx, dy), fontsize=6.5,
                    textcoords="offset points", ha=ha, va="center", color=INK,
                    linespacing=0.95,
                    zorder=4, bbox=dict(facecolor="white", edgecolor="none",
                                        pad=0.3, alpha=0.85))
    ax.set_xlim(-1.8, 13.5)
    ax.set_ylim(0.2, 10.2)
    ax.set_aspect("equal")
    ax.axis("off")


def figures(loss, loss_w, west):
    fig, ax = plt.subplots(figsize=(3.45, 2.95))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#b7d3f6", "#2a78d6", "#0d366b"])
    norm = matplotlib.colors.Normalize(55, 100)
    draw_grid(ax, lambda e: dict(color=cmap(norm(100 * float(loss[e]))),
                                 linewidth=1 + 2 * (float(loss[e]) - .55) / .45),
              lambda b: "#52514e")
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), ax=ax,
                       orientation="horizontal", fraction=0.05, pad=0.02,
                       aspect=40, shrink=0.8)
    bar.set_label(T["lost"], fontsize=7)
    bar.ax.tick_params(labelsize=6.5, length=2)
    bar.outline.set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig("fig_map.png", dpi=300)


    order = sorted(LINES, key=lambda e: (loss[e], loss_w[e]))
    y = np.arange(len(order))
    a = [100 * float(loss[e]) for e in order]
    b = [100 * float(loss_w[e]) for e in order]
    fig, ax = plt.subplots(figsize=(3.25, 4.5))
    ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color="#c3c2b7", linewidth=1)
    ax.scatter(b, y, s=18, facecolor="white", edgecolor="#eb6834", linewidth=1.2,
               label=T["weighted"], zorder=2)
    ax.scatter(a, y, s=20, color=BLUE, label=T["unweighted"], zorder=3)
    ax.set_yticks(y, [name(e) for e in order], fontsize=7)
    for t, e in zip(ax.get_yticklabels(), order):
        if e in (NORTH, SOUTH):
            t.set_fontweight("bold")
    ax.set_xlim(30, 103)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel(T["lost"])
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=2,
               frameon=False, fontsize=8)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.965))
    fig.savefig("fig_rank.png", dpi=300)


    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    side = lambda b: BLUE if b in west else "#1baf7a"
    draw_grid(ax, lambda e: dict(color=RED, linewidth=1.4, linestyle=(0, (2.5, 2)))
              if e in (NORTH, SOUTH) else dict(color=side(e[0]), linewidth=1.3), side)
    for e, t, dy, dx in ((NORTH, T["first"], -9, -12), (SOUTH, T["second"], 4, 0)):
        x = (POS[e[0]][0] + POS[e[1]][0]) / 2
        ax.annotate(t, (x, POS[e[0]][1]), xytext=(dx, dy), ha="center", fontsize=6.5,
                    textcoords="offset points", color=RED, va="center")
    ax.text(-1.7, 10.2, T["west"].format(len(west)), color=BLUE, fontsize=7,
            va="top", ha="left", fontweight="bold")
    ax.text(13.4, 10.2, T["east"].format(N - len(west)), color="#13865d",
            fontsize=7, va="top", ha="right", fontweight="bold")
    fig.tight_layout(pad=0.2)
    fig.savefig("fig_split.png", dpi=300)


def figure_new_lines(rows):
    fig, ax = plt.subplots(figsize=(3.25, 2.7))
    for ok, color, marker, text in ((False, "#eb6834", "^", T["still"]),
                                    (True, BLUE, "o", T["fixed"])):
        part = [r for r in rows if r[4] == ok]
        ax.scatter([r[2] for r in part], [r[3] for r in part], s=15, color=color,
                   marker=marker, edgecolor="white", linewidth=0.4, label=text)
    for u, v, dx, dy, ha in ((13, 19, 14, 34, "left"), (6, 22, 2, -12, "right")):
        r = next(r for r in rows if r[:2] == (u, v))
        ax.annotate(name((u, v)), (r[2], r[3]), xytext=(dx, dy), fontsize=8,
                    textcoords="offset points", ha=ha, color=INK,
                    arrowprops=dict(arrowstyle="-", color="#898781", linewidth=0.6))
    ax.set_xlabel(T["xnew"])
    ax.set_ylabel(T["ynew"])
    if ID:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlim(1, 5.2)
    ax.set_ylim(12, 33)
    ax.set_yticks([15, 20, 25, 30])
    ax.grid(color="#e1e0d9", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", handletextpad=0.1,
              bbox_to_anchor=(-0.02, -0.02))
    fig.tight_layout(pad=0.3)
    fig.savefig("fig_new.png", dpi=300)


def main():
    set_font()
    print("1. Validation on graphs with a known number of spanning trees")
    for n in (4, 6, 8):
        K = [(a, b, 1) for a, b in combinations(range(1, n + 1), 2)]
        C = [(i, i % n + 1, 1) for i in range(1, n + 1)]
        print(f"   K{n}: {count_trees(K, n)} (Cayley {n ** (n - 2)}),"
              f"  C{n}: {count_trees(C, n)} (expected {n})")
        assert count_trees(K, n) == n ** (n - 2) and count_trees(C, n) == n

    total = count_trees(LINES)
    lam = np.linalg.eigvalsh(np.array(laplacian(LINES), float))
    print(f"\n2. Java-Bali grid: {N} buses, {len(LINES)} lines, {total} spanning"
          f" trees (eigenvalue check: {np.prod(lam[1:]) / N:.4f})")

    loss = {e: tree_loss(LINES, e) for e in LINES}
    loss_w = {e: tree_loss(LINES, e, weighted=True) for e in LINES}
    assert sum(loss.values()) == sum(loss_w.values()) == N - 1

    for table, weighted in ((loss, False), (loss_w, True)):
        inv = np.zeros((N, N))
        inv[1:, 1:] = np.linalg.inv(
            np.array(laplacian(LINES, weighted=weighted), float)[1:, 1:])
        for e in LINES:
            b = np.zeros(N)
            b[e[0] - 1], b[e[1] - 1] = 1, -1
            w = 1 / float(e[2]) if weighted else 1
            assert abs(w * b @ inv @ b - float(table[e])) < 1e-9
    print("   shortcut formula agrees for all lines\n")
    rows = sorted(LINES, key=lambda e: (-loss[e], -loss_w[e]))
    with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["line", "X_pu", "trees_left", "loss_pct", "weighted_loss_pct"])
        for e in rows:
            left = count_trees(without(LINES, e))
            out.writerow([name(e), e[2], left, f"{100 * float(loss[e]):.1f}",
                          f"{100 * float(loss_w[e]):.1f}"])
            print(f"   {name(e):<30}{str(left):>6}{float(loss[e]):>8.1%}"
                  f"{float(loss_w[e]):>8.1%}")

    pairs = splitting_pairs(LINES)
    safe = sum(1 for e in LINES if loss[e] < 1)
    print(f"\n3. {len(pairs)} of {safe * (safe - 1) // 2} pairs split the grid")
    chains = {frozenset({e} | {x for p in pairs if e in p for x in p})
              for e in LINES if any(e in p for p in pairs)}
    for c in sorted(chains, key=lambda c: (-len(c), min(LINES.index(e) for e in c))):
        print(f"   {len(c)} lines in series: {', '.join(name(e) for e in LINES if e in c)}")
    print("   2019 pair splits the grid:", (NORTH, SOUTH) in pairs)
    west = component(without(LINES, NORTH, SOUTH), 1)
    print("   west:", [BUSES[b - 1] for b in sorted(west)])

    print("\n4. One extra line")
    for u, v in ((13, 14), (13, 19), (13, 20), (14, 19)):
        new = LINES + [(u, v, "1.0")]
        still = count_trees(without(new, NORTH, SOUTH)) == 0
        print(f"   {BUSES[u-1]}-{BUSES[v-1]}: trees x{float(count_trees(new)/total):.2f},"
              f" splitting pairs {len(splitting_pairs(new))}, 2019 pair splits: {still}")

    rows = all_new_lines()
    rank = 1 + next(i for i, r in enumerate(rows) if r[:2] == (13, 19))
    print(f"   all {len(rows)} candidates: {sum(r[4] for r in rows)} fix the 2019 pair;"
          f" Mandirancan-Tasikmalaya is number {rank} by trees")
    for r in rows[:5]:
        print(f"   {BUSES[r[0]-1]}-{BUSES[r[1]-1]}: x{r[2]:.2f}, {r[3]} pairs")
    figure_new_lines(rows)

    P = N + 1
    new = without(LINES, NORTH) + [(13, P, 1), (P, 14, 1)]
    pem = {e: tree_loss(new, e, P) for e in new}
    top = sorted(pem.items(), key=lambda t: -t[1])
    print("\n5. With Pemalang:", count_trees(new, P), "trees; top:",
          [(e[:2], round(100 * float(v), 1)) for e, v in top[:11]])
    print("   pairs:", len(splitting_pairs(new, P)))
    figures(loss, loss_w, west)


if __name__ == "__main__":
    main()