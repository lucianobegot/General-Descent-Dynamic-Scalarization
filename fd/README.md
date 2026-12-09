# Front Descent comparison

This experiment compares GD, FD-SD, and FD-BB in Julia on 19 analytical
problems. The Julia FD implementation follows the official reference of
Lapucci, Mansueto, and Pucci at commit
`00c727a4673dff1e212322a1612b44f1a54fa189`. See the [article](https://arxiv.org/abs/2405.08450) and the
[official Python code](https://github.com/pierlumanzu/fd_framework/tree/00c727a4673dff1e212322a1612b44f1a54fa189). The safeguard used in the
experiments applies only to IKK1.

## Setup

From the repository root, use Julia 1.12.6 and Python 3.10.

```bash
julia --project=fd -e "using Pkg; Pkg.instantiate()"
python -m pip install -r fd/requirements.txt
```

All three solvers run in Julia. The Python scripts start the Julia worker,
filter the final archives with NumPy and moocore, and produce the tables and
profiles.

FD uses Gurobi 12.0.3 for the three-objective subproblems. Set
`FD_GUROBI_LIB` to the full path of the vendor library
(`libgurobi120.so` on Linux or `gurobi120.dll` on Windows) and configure your
Gurobi license in the usual way. The AP2 smoke test needs no Gurobi license.

## Run

```bash
python fd/run_fd_campaign.py --dry-run
python fd/run_fd_campaign.py --smoke
python fd/analyze_fd_campaign.py results/fd_smoke
```

The dry run verifies the 95 frozen starting-point files and enumerates 855
cases. The smoke test runs the three methods on AP2, block 1, at 5 seconds.
To run the complete campaign:

```bash
python fd/run_fd_campaign.py
python fd/analyze_fd_campaign.py results/fd_campaign
```

The runner is serial and uses one Julia thread and one BLAS thread. For a
subset, pass `--problems=MOP5,IKK1 --blocks=1 --budgets=5` and use a separate
`--output` directory. Pass `--julia` if Julia is installed outside PATH.
A repeated command checks completed outputs before skipping them. If a case
was interrupted before its summary was written, move that incomplete case
directory aside before retrying. Use a new output directory if you change
the code, configuration, or selection.

## Protocol and output

Each block starts FD-SD and FD-BB from the five published points. GD uses
these first, with six initial weights per starting point, then continues
its multistart procedure. The nominal budgets are 5, 15, and 30 seconds,
with a 0.5-second reserve. FD recalculates hypervolume after each outer
iteration. The stabilization test is disabled for this experiment.
Warm-up is outside the reported method time.

Each completed case contains the starting points used, decision and
objective archives, and a summary with the internal time, objective
recomputation time, exact nondominance filtering time, and their sum
(complete time). ND/s uses complete time in the profiles. The analysis
uses common normalization for each problem, block, and budget. It reports
hypervolume for the 18 applicable problems and Gamma for all 19. The
published plots use the 15-second output. Each budget also has its own
block results, means, sample standard deviations, and win counts.

The solver budgets are measured on the machine running the code. A fresh
time-limited run can complete a different number of iterations or GD
trajectories. To rebuild the analysis of a preserved run, pass its
`block_metrics.csv` to `analyze_fd_campaign.py`.

See `FD_LICENSE.txt` and `NUMPY_LICENSE.txt` for the upstream notices.
