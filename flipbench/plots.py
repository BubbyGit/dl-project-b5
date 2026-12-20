import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from flipbench.reference import paper_value
from flipbench.summarize import FLIP_ORDER

ink = "#172F46"
grey = "#61778A"
blue = "#3562BC"
teal = "#00796E"
orange = "#BD5226"
colors = dict(zip(FLIP_ORDER, (grey, blue, teal)))
marks = dict(zip(FLIP_ORDER, ("s", "o", "D")))


def canvas(title, note):
    fig = Figure(figsize=(10, 5.6))
    fig.text(.055, .89, title, size=19, weight="bold")
    fig.text(.055, .828, "CIFAR-10   /   без TTA   /   " + note, color=grey, size=11)
    return fig


def grid(ax, axis):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DFE6EC", lw=.9)


def accuracy(groups, means):
    fig = canvas("Точность на тестовой выборке", "translate = 2   /   50 сидов, среднее и 95% ДИ")
    ax = fig.add_axes([.16, .17, .69, .58])
    grid(ax, "x")
    ticks = []
    for j, e in enumerate((10, 20)):
        for i, f in enumerate(FLIP_ORDER):
            y = 6 - 4*j - i
            ticks.append(y)
            m = means[e, 2, f]
            x = [r["val_acc"] * 100 for r in groups[e, 2][f].values()]
            dy = np.random.default_rng(42).uniform(-.22, .22, m.n)
            ax.scatter(x, y + dy, s=17, color=colors[f], alpha=.22, edgecolors="none")
            ax.errorbar(m.mean, y, xerr=m.ci95, fmt=marks[f], color=colors[f], lw=2, capsize=5)
            ax.text(1.05, y, f"{m.mean:.3f}%", transform=ax.get_yaxis_transform(),
                    color=colors[f], weight="bold", va="center")
        ax.text(-.025, 6.72 - 4*j, f"{e} эпох", transform=ax.get_yaxis_transform(), ha="right", weight="bold")
    ax.set_yticks(ticks, list(FLIP_ORDER) * 2)
    ax.set_ylim(-.45, 7)
    ax.axhline(3, lw=1, color="#DFE6EC")
    ax.set_xlabel("Точность, %")
    return fig


def effect(diffs):
    fig = canvas("Alternating − random", "translate = 2   /   50 пар, средняя разность и 95% ДИ")
    ax = fig.add_axes([.16, .21, .77, .52])
    grid(ax, "x")
    ax.axvline(0, color=grey, lw=1.4)
    for y, e in enumerate((20, 10)):
        d = diffs[e, 2, "alternating", "random"]
        ax.errorbar(d.diff, y, xerr=d.ci_high - d.diff, fmt="o", ms=10, capsize=8, lw=3, color=teal)
        ax.text(d.diff, y+.22, f"{d.diff:+.3f}   [{d.ci_low:.3f}, {d.ci_high:.3f}]",
                ha="center", color=teal, weight="bold")
    ax.set_xlim(-.025, max(.26, ax.get_xlim()[1]))
    ax.set_ylim(-.42, 1.65)
    ax.set_yticks([0, 1], ["20 эпох", "10 эпох"])
    ax.xaxis.set_major_locator(MultipleLocator(.05))
    ax.set_xlabel("Разница в точности, п.п.")
    return fig


def translate(diffs, expected):
    fig = canvas("Выигрыш alternating при разных сдвигах", "10 эпох   /   50 пар, 95% ДИ")
    ax = fig.add_axes([.12, .17, .82, .60])
    grid(ax, "y")
    x = list(expected)
    ds = [diffs[10, t, "alternating", "random"] for t in x]
    y = [d.diff for d in ds]
    ax.axhline(0, color=grey, lw=1)
    ax.errorbar(x, y, yerr=[d.ci_high - d.diff for d in ds], color=teal, lw=2.5,
                fmt="o-", ms=8, capsize=6, label="Эксперимент")
    ax.plot(x, list(expected.values()), "s--", color=orange, lw=1.6, label="Прогноз")
    for t, d in zip(x, ds):
        ax.annotate(f"{d.diff:+.3f}", (t, d.ci_high), (0, 8), textcoords="offset points",
                    ha="center", color=teal, weight="bold")
    ax.set_xticks(x)
    ax.margins(x=.12, y=.15)
    ax.set_ylim(bottom=-.01)
    ax.set_ylabel("Alternating − random, п.п.")
    ax.set_xlabel("Translate, пиксели")
    ax.legend(loc="upper right", frameon=False, ncol=2)
    return fig


def paper(means):
    fig = canvas("Сравнение с таблицей 6", "translate = 2   /   50 сидов, среднее и 95% ДИ")
    ax = fig.add_axes([.26, .17, .39, .55])
    grid(ax, "x")
    ax.axvspan(-.15, .15, color="#EEF7F5", zorder=-1)
    for x in (-.15, .15):
        ax.axvline(x, color=teal, ls="--", lw=1.3)
    ax.axvline(0, color=grey, lw=1.3)
    labels = []
    for j, e in enumerate((10, 20)):
        for i, f in enumerate(FLIP_ORDER):
            y = 5 - 3*j - i
            labels.append(f"{e} эпох   /   {f}")
            m = means[e, 2, f]
            ref = paper_value(e, False, f)
            ax.errorbar(m.mean-ref, y, xerr=m.ci95, fmt=marks[f], color=colors[f], capsize=4, lw=2)
            for x, v in ((.74, ref), (.90, m.mean)):
                fig.text(x, .17 + .55*(y+.5)/6, f"{v:.4f}", ha="center", va="center")
    for x, label in ((.74, "Статья, %"), (.90, "У нас, %")):
        fig.text(x, .75, label, ha="center", color=grey, weight="bold")
    ax.axhline(2.5, color="#CCD8DF", lw=1)
    ax.set_yticks(range(5, -1, -1), labels)
    ax.set_ylim(-.5, 5.5)
    ax.set_xticks([-.15, -.075, 0, .075, .15], ["−0.15", "−0.075", "0", "0.075", "0.15"])
    ax.set_xlabel("Отклонение от статьи, п.п.  (допуск ±0.15)")
    return fig


def history(groups):
    fig = canvas("Точность по эпохам", "translate = 2   /   среднее по 50 сидам")
    for j, e in enumerate((10, 20)):
        ax = fig.add_axes([.10+.46*j, .16, .385, .51])
        grid(ax, "y")
        for f in FLIP_ORDER:
            rows = groups[e, 2][f].values()
            acc = [[h["val_acc"] for h in r["history"]] for r in rows]
            ax.plot(range(1, e+1), 100*np.mean(acc, axis=0), marker=marks[f], ms=4, lw=1.7,
                    color=colors[f], label=f)
        ax.set_title(f"{e} эпох", weight="bold", size=12, pad=9)
        ax.set_xticks([1, 2, 4, 6, 8, 10] if e == 10 else [1, 4, 8, 12, 16, 20])
        ax.set_ylim(60, 96)
        ax.set_xlabel("Эпоха")
        if j == 0:
            ax.set_ylabel("Точность, %")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .811),
               frameon=False, ncol=3, fontsize=11)
    return fig


def figures(path, groups, means, diffs, expected):
    path.mkdir(exist_ok=True)
    style = {"font.size": 11, "text.color": ink, "axes.labelcolor": ink, "axes.labelpad": 9,
             "xtick.color": grey, "ytick.color": ink, "svg.hashsalt": "b5"}
    with mpl.rc_context(style):
        plots = [accuracy(groups, means), effect(diffs), translate(diffs, expected), paper(means), history(groups)]
        for fig, name in zip(plots, ("accuracy", "effect", "translate", "table6", "history")):
            fig.savefig(path / f"{name}.png", dpi=220)
            svg = path / f"{name}.svg"
            fig.savefig(svg, metadata={"Date": None})
            text = svg.read_text(encoding="utf-8").replace(" \n", "\n")
            svg.write_text(text, encoding="utf-8")
