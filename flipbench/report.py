import argparse
import csv
import math
from pathlib import Path
from statistics import median

from flipbench.config import load_experiment
from flipbench.reference import paper_value
from flipbench.stats import compare_paired, describe
from flipbench.summarize import CONTRASTS, FLIP_ORDER, METRICS, group_runs
from flipbench.sweep import REPO_ROOT, read_jsonl

EXPECTED = {0: 0.25, 2: 0.18, 4: 0.10}


def check(runs, sessions):
    keys = set()
    for name in ("table6", "translate"):
        exp = load_experiment(REPO_ROOT / "configs" / f"{name}.yaml")
        keys.update(s.key() for s in exp.runs())

    first = None
    for r in runs:
        k = r["seed"], r["epochs"], r["flip"], r["translate"]
        if k not in keys:
            raise ValueError(f"duplicate or unknown run: {k}")
        keys.remove(k)

        sid = r["session"]
        if sid not in sessions or r.get("gpu") != sessions[sid].get("gpu"):
            raise ValueError(f"session: {k}")
        env = sessions[sid]["environment"]
        if first is None:
            first = env
        if any(env[key] != first[key] for key in ("code", "torch", "torchvision", "cuda", "cudnn", "python")):
            raise ValueError(f"mixed environments: {sid}")
        if env["gpu"]["name"] != first["gpu"]["name"]:
            raise ValueError(f"mixed GPUs: {sid}")
        h = r["history"]
        if len(h) != r["epochs"] or r["steps"] != 48 * len(h) or r["tta_level"] != 2:
            raise ValueError(f"settings: {k}")
        if h[-1]["val_acc"] != r["val_acc"] or not 0 <= r["tta_val_acc"] <= 1:
            raise ValueError(f"accuracy: {k}")
        if not all(0 < r[key] < math.inf for key in ("train_time_s", "tta_time_s", "wall_time_s")):
            raise ValueError(f"time: {k}")
        for i, row in enumerate(h, 1):
            valid = 0 <= row["train_acc"] <= 1 and 0 <= row["val_acc"] <= 1 and row["train_loss"] >= 0
            if row["epoch"] != i or not valid or not all(map(math.isfinite, row.values())):
                raise ValueError(f"history: {k}, epoch {i}")
    if keys:
        raise ValueError(f"missing runs: {len(keys)}, first: {min(keys)}")


def scores(groups, metric):
    means, pairs = {}, {}
    for (e, t), rows in groups.items():
        acc = {}
        for f in FLIP_ORDER:
            acc[f] = {s: 100 * r[metric] for s, r in rows[f].items()}
            means[e, t, f] = describe(acc[f].values())
        for a, b in CONTRASTS:
            pairs[e, t, a, b] = compare_paired(acc[a], acc[b])
    return means, pairs


def write(folder, name, columns, rows):
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


def tables(path, groups, sessions, results):
    path.mkdir(exist_ok=True)
    paper, pairs, shifts, times = [], [], [], []
    for metric, tta, _ in METRICS:
        means, diffs = results[metric]
        for e in (10, 20):
            for f in FLIP_ORDER:
                m = means[e, 2, f]
                ref = paper_value(e, tta, f)
                paper.append([e, f, int(tta), m.n, f"{ref:.4f}", f"{m.mean:.4f}", f"{m.std:.4f}",
                              f"{m.mean-m.ci95:.4f}", f"{m.mean+m.ci95:.4f}", f"{m.mean-ref:.4f}"])
        for e, t in sorted(groups):
            for a, b in CONTRASTS:
                d = diffs[e, t, a, b]
                pairs.append([int(e), t, int(tta), a, b, d.n, f"{d.diff:.4f}", f"{d.ci_low:.4f}",
                              f"{d.ci_high:.4f}", f"{d.p_paired:.6g}", f"{d.correlation:.4f}"])
        gains = {}
        for t in EXPECTED:
            rows = groups[10, t]
            gains[t] = {s: 100 * (r[metric] - rows["random"][s][metric])
                        for s, r in rows["alternating"].items()}
        for t in EXPECTED:
            change = ["", "", ""]
            if t != 2:
                c = compare_paired(gains[t], gains[2])
                change = [f"{c.diff:.4f}", f"{c.ci_low:.4f}", f"{c.ci_high:.4f}"]
            d = diffs[10, t, "alternating", "random"]
            acc = [f"{means[10, t, f].mean:.4f}" for f in FLIP_ORDER]
            shifts.append([t, int(tta), d.n, *acc, "" if tta else EXPECTED[t], f"{d.diff:.4f}",
                           f"{d.ci_low:.4f}", f"{d.ci_high:.4f}", *change])

    for (e, t), rows in sorted(groups.items()):
        batch = [r for mode in rows.values() for r in mode.values()]
        sec = [r["wall_time_s"] for r in batch]
        gpus = {r.get("gpu", 0) for r in batch}
        env = sessions[batch[0]["session"]]["environment"]
        times.append([int(e), t, len(sec), f"{median(sec):.3f}", f"{sum(sec):.3f}", len(gpus),
                      env["gpu"]["name"], env["python"], env["torch"], env["cuda"]])

    write(path, "table6", ["epochs", "flip", "tta", "n", "paper_pct", "mean_pct", "sd_pp",
                           "ci95_low_pct", "ci95_high_pct", "ours_minus_paper_pp"], paper)
    write(path, "paired", ["epochs", "translate", "tta", "a", "b", "n", "a_minus_b_pp",
                           "ci95_low_pp", "ci95_high_pp", "p_paired", "correlation"], pairs)
    write(path, "translate", ["translate", "tta", "n_per_flip", "none_pct", "random_pct", "alternating_pct",
                              "expected_pp", "alternating_minus_random_pp", "ci95_low_pp", "ci95_high_pp",
                              "posthoc_gain_vs_t2_pp", "change_ci95_low_pp", "change_ci95_high_pp"], shifts)
    write(path, "time", ["epochs", "translate", "runs", "median_wall_s", "sum_wall_s", "gpu_count",
                         "gpu", "python", "torch", "cuda"], times)


def report(path):
    runs = read_jsonl(path / "runs.jsonl")
    records = read_jsonl(path / "sessions.jsonl")
    sessions = {s["session"]: s for s in records}
    if len(sessions) != len(records):
        raise ValueError("duplicate session")
    check(runs, sessions)
    groups = group_runs(runs)
    results = {k: scores(groups, k) for k, _, _ in METRICS}
    tables(path / "tables", groups, sessions, results)

    from flipbench.plots import figures
    figures(path / "figures", groups, *results["val_acc"], EXPECTED)
    print(f"{len(runs)} runs, {len(groups) * len(FLIP_ORDER)} configurations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=REPO_ROOT / "results" / "final")
    report(parser.parse_args().folder)
