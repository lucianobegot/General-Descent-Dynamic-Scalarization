"""Compute the paper metrics and profiles by time budget."""
import argparse
import csv
from itertools import combinations, product
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np
from moocore import hypervolume

from run_fd_campaign import CONFIG, case_path, check_inputs, checksum, read, read_matrix, save, starts_path

METRICS = {
    "gamma": "min", "hypervolume": "max", "nd": "max",
    "nd_per_s_internal": "max", "nd_per_s_complete": "max",
    "internal": "min", "recompute": "min", "filter": "min", "complete": "min",
}

METHODS = ("GD", "FD-SD", "FD-BB")
COLORS = ("#0072B2", "#D55E00", "#009E73")
STYLES = (("-", 2.5), ("--", 2.25), (":", 2.6))
PROFILES = {"gamma": "gamma", "nd_per_s_complete": "nd_per_sec", "hypervolume": "hypervolume"}


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gamma(front):
    m = front.shape[1]
    return float(np.diff(np.vstack((np.zeros(m), np.sort(front, axis=0), np.ones(m))), axis=0).max())



def records(root, blocks, jobs, methods):
    for block, (problem, budget) in product(blocks, jobs):
        fronts, summaries = [], []
        for method in methods:
            path = case_path(root, problem, block, budget, method)
            s = read(path / "summary.json")
            metrics = path / "final_objectives.csv"
            identity = (problem, block, budget, method)
            if ((s["problem"], s["block"], s["budget"], s["method"]) != identity or not s["passed"]
                    or s["starts_sha256"] != checksum(starts_path(block, problem))
                    or s["archive_sha256"] != checksum(metrics)):
                raise ValueError(f"Failed case audit: {path}")
            front = read_matrix(metrics)
            if front.shape != (s["nd"], s["m"]):
                raise ValueError(f"Invalid archive dimensions: {path}")
            fronts.append(front)
            summaries.append(s)

        union = np.vstack(fronts)
        lower = union.min(axis=0)
        span = union.max(axis=0) - lower
        applicable = union.shape[1] <= 3 and problem not in CONFIG["hv_exclusions"] and np.all(span > 0)
        for s, front in zip(summaries, fronts):
            normal = (front - lower) / np.maximum(span, np.finfo(float).eps)
            hv = float(hypervolume(normal, ref=np.full(s["m"], CONFIG["hv_reference"]))) if applicable else None
            yield dict(problem=problem, block=block, budget=budget, method=s["method"], n=s["n"], m=s["m"],
                       gamma=gamma(normal), hypervolume=hv, raw_count=s["raw_count"],
                       paired_starts=s["paired_starts"], **{k: s[k] for k in METRICS if k not in ("gamma", "hypervolume")})


def statistics_for(values):
    return dict(n=len(values), mean=mean(values) if values else None,
                sd=stdev(values) if len(values) > 1 else None)


def reports(rows, blocks, jobs, methods):
    data = {(r["problem"], r["budget"], r["block"], r["method"]): r for r in rows}
    aggregated, paired, best_sets = [], [], {}
    for problem, budget in jobs:
        for metric, sense in METRICS.items():
            by_method = {m: [data[problem, budget, b, m][metric] for b in blocks] for m in methods}
            included = [i for i in range(len(blocks)) if by_method[methods[0]][i] is not None]
            cells = {}
            key = dict(problem=problem, budget=budget, metric=metric, sense=sense)
            for method, values in by_method.items():
                if included != [i for i, v in enumerate(values) if v is not None]:
                    raise ValueError("Mismatched metric applicability")
                stats = statistics_for([values[i] for i in included])
                if metric != "hypervolume" and stats["n"] != len(blocks):
                    raise ValueError("Unexpected observation count")
                aggregated.append(dict(**key, method=method, **stats))
                cells[method] = stats["mean"]
            for a, b in combinations(methods, 2):
                changes = [by_method[a][i] - by_method[b][i] for i in included]
                paired.append(dict(**key, method=a, baseline=b, **statistics_for(changes)))
            if included:
                if len(included) != len(blocks):
                    raise ValueError(f"Partial applicability for {problem}/{budget}/{metric}")
                best = (min if sense == "min" else max)(cells.values())
                best_sets[problem, budget, metric] = (best, cells)
    return aggregated, paired, best_sets


def panel(ax, data, xmax, eligible):
    right = max(1.02, xmax * 1.045)
    for method, color, (linestyle, linewidth) in zip(METHODS, COLORS, STYLES):
        r = np.asarray(data[method])
        y = np.arange(1, len(r) + 1) / eligible
        ax.step([1, *r, right], [0, *y, len(r) / eligible], where="post", label=method,
                color=color, linestyle=linestyle, linewidth=linewidth)
    ax.set(xscale="log", xlim=(1.0, right), ylim=(0, 1.035),
           xlabel=r"performance ratio $\tau$", ylabel="fraction of problems")
    if xmax < 1.6:
        ax.xaxis.set_major_locator(FixedLocator(sorted({1.0, np.sqrt(xmax), xmax})))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}" if x < 1.1 else f"{x:.1f}"))
    else:
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#C8C8C8", linewidth=0.7, alpha=0.75)
    ax.grid(True, which="minor", color="#E5E5E5", linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.96, edgecolor="#B8B8B8")



def profiles(output, best_sets, budgets, methods):
    plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 9.2,
                         "ytick.labelsize": 9.2, "pdf.fonttype": 42, "ps.fonttype": 42})
    wins = []
    for budget, (metric, sense) in product(budgets, METRICS.items()):
        eligible = [(best, cells) for (_, b, m), (best, cells) in best_sets.items() if (b, m) == (budget, metric)]
        groups = [[m for m in methods if math.isclose(cells[m], best, rel_tol=1e-12, abs_tol=1e-14)]
                  for best, cells in eligible]
        traces = {}
        for method, label in zip(methods, METHODS):
            ratios = []
            for best, cells in eligible:
                value = cells[method]
                a, b = (value, best) if sense == "min" else (best, value)
                ratios.append(a / b if b > 0 else (1.0 if a == 0 else math.inf))
            traces[label] = sorted(r for r in ratios if math.isfinite(r))
            wins.append(dict(budget=budget, metric=metric, sense=sense, method=method, eligible=len(eligible),
                             best_or_tied=sum(method in group for group in groups),
                             best_only=sum(group == [method] for group in groups)))
        if metric in PROFILES and eligible:
            xmax = max((r for trace in traces.values() for r in trace), default=1.0)
            fig, ax = plt.subplots(figsize=(3.55, 2.85))
            panel(ax, traces, xmax, len(eligible))
            fig.tight_layout(pad=0.6)
            fig.savefig(output / f"performance_profile_fd_{PROFILES[metric]}_{budget}s.pdf", bbox_inches="tight")
            plt.close(fig)
    return wins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, help="Result directory, or a preserved block_metrics.csv")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.results.is_file():
        with args.results.open(encoding="utf-8", newline="") as stream:
            rows = [{k: (int(v) if k in ("block", "budget") else
                         v if k in ("problem", "method") else float(v) if v else None)
                     for k, v in row.items()} for row in csv.DictReader(stream)]
        blocks = sorted({r["block"] for r in rows})
        jobs = sorted({(r["problem"], r["budget"]) for r in rows})
        methods = CONFIG["methods"]
        output = args.output or args.results.with_name("fd_analysis")
    else:
        check_inputs()
        index = read(args.results / "run_index.json")
        if not index["passed"]:
            raise ValueError("Run the campaign audit first")
        blocks, methods = index["blocks"], index["methods"]
        jobs = list(product(index["problems"], index["budgets"]))
        rows = list(records(args.results, blocks, jobs, methods))
        if index["cases"] != len(rows):
            raise ValueError("Unexpected result count")
        output = args.output or args.results / "analysis"
    budgets = sorted({budget for _, budget in jobs})
    expected = {(problem, budget, block, method) for (problem, budget), block, method in product(jobs, blocks, methods)}
    actual = {(r["problem"], r["budget"], r["block"], r["method"]) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Incomplete or duplicate comparison")
    if any(not math.isfinite(v) for row in rows for v in row.values() if isinstance(v, float)):
        raise ValueError("Nonfinite block metric")
    aggregated, paired, best_sets = reports(rows, blocks, jobs, methods)
    output.mkdir(parents=True)
    wins = profiles(output, best_sets, budgets, methods)
    for name, table in (("block_metrics", rows), ("means_and_sd", aggregated),
                        ("paired_differences", paired), ("wins", wins)):
        save_csv(output / f"{name}.csv", table)
    save(output / "postprocess_index.json", dict(passed=True, cases=len(rows), blocks=blocks, budgets=budgets))


if __name__ == "__main__":
    main()
