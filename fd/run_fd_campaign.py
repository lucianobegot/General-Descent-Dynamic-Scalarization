"""Run the Julia time-budget comparison from the frozen paired starts."""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "fd_campaign.json").read_text(encoding="utf-8"))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def case_path(root, problem, block, budget, method):
    return root / f"block_{block}" / problem / f"{budget}s" / method


def starts_path(block, problem):
    return HERE / "starts" / f"block_{block}" / f"{problem}.csv"


def check_inputs():
    hashes = read(HERE / "starts_sha256.json")
    paths = [starts_path(b, p) for b, p in product(CONFIG["blocks"], CONFIG["problems"])]
    if len(hashes) != len(paths):
        raise ValueError("Unexpected number of paired inputs")
    for path in paths:
        if checksum(path) != hashes[path.relative_to(HERE / "starts").as_posix()]:
            raise ValueError(f"Paired starting points changed: {path}")


def read_matrix(path):
    import numpy as np

    values = np.loadtxt(path, delimiter=",", ndmin=2)
    if not values.size or not np.all(np.isfinite(values)):
        raise ValueError(f"Empty or nonfinite matrix: {path}")
    return values


class JuliaWorker:
    def __init__(self, julia, log):
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
        self.process = subprocess.Popen(
            [julia, "--startup-file=no", "--threads=1", f"--project={HERE}", str(HERE / "worker.jl")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", env=env,
        )
        self.receive("READY")

    def receive(self, prefix):
        for line in self.process.stdout:
            if line.rstrip() == prefix or line.startswith(prefix + "\t"):
                return line.rstrip()
        raise RuntimeError("Julia worker stopped. See julia.log.")

    def request(self, command, **job):
        self.process.stdin.write(command + "\t" + json.dumps(job) + "\n")
        self.process.stdin.flush()
        return json.loads(self.receive("RESULT").split("\t", 1)[1])

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()


def run_case(worker, output, problem, block, budget, method):
    from time import perf_counter
    import numpy as np
    from moocore import is_nondominated

    output.mkdir(parents=True, exist_ok=False)
    start = starts_path(block, problem)
    report = worker.request("RUN", problem=problem, block=block, budget=budget, method=method,
                            starts=str(start), output=str(output), reserve=CONFIG["reserve_seconds"])
    raw = output / "raw_points.csv"
    recomputed = output / "recomputed.csv"
    check = worker.request("RECOMPUTE", problem=problem, points=str(raw), values=str(recomputed))
    points = read_matrix(raw)
    values = read_matrix(recomputed)
    solver_values = read_matrix(output / "raw_solver_objectives.csv")
    paired = read_matrix(start)
    used = read_matrix(output / "used_starts.csv")
    paired_count = min(len(used), len(paired))
    if not np.array_equal(used[:paired_count], paired[:paired_count]) or (method != "GD" and len(used) != len(paired)):
        raise ValueError(f"Wrong starting points: {output}")
    if (points.shape != (len(values), check["n"]) or values.shape != (len(points), check["m"])
            or solver_values.shape != values.shape or np.max(np.abs(values - solver_values)) > 1e-9):
        raise ValueError(f"Invalid archive: {output}")

    # Match the common final filter and the clock boundaries of the paper.
    started = perf_counter()
    unique, first = np.unique(values, axis=0, return_index=True)
    indices = np.sort(first[is_nondominated(unique, keep_weakly=True)])
    filtering = perf_counter() - started
    if not len(indices) or not np.all(is_nondominated(values[indices], keep_weakly=True)):
        raise ValueError(f"Invalid filtered archive: {output}")
    np.savetxt(output / "final_points.csv", points[indices], delimiter=",", fmt="%.17g")
    np.savetxt(output / "final_objectives.csv", values[indices], delimiter=",", fmt="%.17g")

    internal = report["internal"]
    complete = internal + check["seconds"] + filtering
    if not (budget - CONFIG["max_early_seconds"] <= internal <= budget + CONFIG["max_overshoot_seconds"]):
        raise ValueError(f"Time {internal:.4f}s outside the {budget}s audit window: {output}")
    if report["iterations"] <= 0 or (method == "GD" and report["successes"] != report["trajectories"]):
        raise ValueError(f"Solver audit failed: {output}")
    if method != "GD" and report["hv_calls"] != report["iterations"]:
        raise ValueError(f"Expected one hypervolume check per iteration: {output}")
    report.update(problem=problem, block=block, budget=budget, method=method, n=check["n"], m=check["m"],
                  passed=True, recompute=check["seconds"], filter=filtering, complete=complete,
                  raw_count=len(values), nd=len(indices), paired_starts=paired_count,
                  nd_per_s_internal=len(indices)/internal, nd_per_s_complete=len(indices)/complete,
                  starts_sha256=checksum(start), archive_sha256=checksum(output / "final_objectives.csv"))
    save(output / "summary.json", report)
    return report


def selection(value, default, convert=str):
    selected = tuple(map(convert, value.split(","))) if value else tuple(default)
    if len(set(selected)) != len(selected) or any(x not in default for x in selected):
        raise ValueError(f"Invalid selection {selected}; choose from {default}")
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--julia", default="julia")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Use AP2, block 1, 5 seconds per method")
    p.add_argument("--problems", help="Comma-separated names")
    p.add_argument("--blocks", help="Comma-separated block numbers")
    p.add_argument("--budgets", help="Comma-separated time limits in seconds")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.smoke and any((args.problems, args.blocks, args.budgets)):
        p.error("Use either --smoke or explicit selectors")
    cfg = CONFIG
    check_inputs()
    problems = ("AP2",) if args.smoke else selection(args.problems, cfg["problems"])
    blocks = (1,) if args.smoke else selection(args.blocks, cfg["blocks"], int)
    budgets = (5,) if args.smoke else selection(args.budgets, cfg["budgets"], int)
    methods = cfg["methods"]
    jobs = list(product(blocks, problems, budgets))
    cases = len(jobs) * len(methods)
    if args.dry_run:
        print(f"dry_run_ok=1,cases={cases}")
        return
    root = (args.output or Path("results") / ("fd_smoke" if args.smoke else "fd_campaign")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(problems=list(problems), blocks=list(blocks), budgets=list(budgets), methods=methods,
                    protocol_sha256=checksum(HERE / "fd_campaign.json"))
    if (root / "settings.json").exists() and read(root / "settings.json") != settings:
        raise ValueError("Use a separate output directory for a different case selection")
    save(root / "settings.json", settings)
    with (root / "julia.log").open("a", encoding="utf-8") as log:
        worker = JuliaWorker(args.julia, log)
        try:
            for block, problem, budget in jobs:
                offset = (cfg["problems"].index(problem) + cfg["budgets"].index(budget) + block - 1) % len(methods)
                times = []
                for method in methods[offset:] + methods[:offset]:
                    path = case_path(root, problem, block, budget, method)
                    if (path / "summary.json").is_file():
                        s = read(path / "summary.json")
                        if (not s["passed"] or s["starts_sha256"] != checksum(starts_path(block, problem))
                                or s["archive_sha256"] != checksum(path / "final_objectives.csv")):
                            raise ValueError(f"Completed case failed revalidation: {path}")
                    else:
                        s = run_case(worker, path, problem, block, budget, method)
                    times.append(s["internal"])
                    print(f"{problem} block={block} budget={budget} {method} {s['internal']:.4f}s", flush=True)
                if max(times) - min(times) > cfg["max_spread_seconds"]:
                    raise ValueError(f"Unmatched times: {problem}, block {block}, budget {budget}")
        finally:
            worker.close()
    save(root / "run_index.json", dict(passed=True, cases=cases, **settings))


if __name__ == "__main__":
    main()
