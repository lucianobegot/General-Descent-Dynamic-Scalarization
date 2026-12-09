# The analytical problems use the same decision and objective coordinates
# for the solver and the reported archive.
function archive_rows(problem, points, n, m)
    rows = NamedTuple[]
    for x in points
        point = Float64.(x)
        reported_f = [Float64(SDProject.evalf(n, x, i)) for i in 1:m]
        SDProject.PROBLEM = problem
        solver_f = [Float64(SDProject.evalf(n, x, i)) for i in 1:m]
        all(isfinite, point) && all(isfinite, reported_f) && all(isfinite, solver_f) || continue
        push!(rows, (; point, reported_f))
    end
    return rows
end

function run_gd(problem, block, budget, starts_path, output_dir, reserve)
    SDProject.PROBLEM = problem
    n, m, warm_x, lower, upper, _, _, _ = inip(problem, 990_001)
    paired_matrix = Matrix{Float64}(readdlm(starts_path, ',', Float64))
    size(paired_matrix, 1) >= 5 || error("fewer than five paired starts")
    size(paired_matrix, 2) == n || error("paired-start dimension mismatch")
    paired_starts = [collect(paired_matrix[i, :]) for i in 1:5]

    # Compile the complete scientific path outside timing.  The v1 warm-up used
    # collect=false, so the first three-objective case still paid compilation for
    # collection and the Pareto-criticality certificate inside its 5 s budget.
    warm_stats = GeneralDescent!(n, m, copy(warm_x);
        ref_policy=:max, M=10, w0=fill(1.0/m,m), iprint=false, maxiter=3,
        epsopt=1e-5, weight_update=:uniform_admissible,
        weight_acceptance=:descent, step2_mode=:reference,
        step3_mode=:nonmonotone, split_alpha=0.0,
        rng=MersenneTwister(990_002), collect=true,
        collect_filter_style=:during, collect_archive_mode=:incremental_output,
        collect_alpha=1e-3, collect_atol=1e-12, collect_metric=:component_span,
        collect_separation_rule=:paper_existing_archive,
        collect_prescreen_separation=true,
        collect_grad_gate=true, collect_lambda=1e-2,
        collect_gate_mode=:relative_local, collect_on_weight_change=true,
        force_collect_requires_novelty=true, always_collect_final=true,
        pc_check=true, pc_sigma=1e-1, pc_tau=1e-2,
        pc_tau_mode=:relative_grad_scale2, pc_maxiter=2000,
        pc_decision_rule=:norm_certificate,
        time_limit=5.0)[3]
    warm_rows = archive_rows(problem, warm_stats.nd_x, n, m)
    warm_archive = SDProject.PersistentNDArchive(Float64, m; atol=1e-12)
    for row in warm_rows
        SDProject.add_to_nd_archive!(warm_archive, Float64.(row.reported_f))
    end
    simplex_weights(m, 6, 990_003 + 1000m)

    archive = SDProject.PersistentNDArchive(Float64, m; atol=1e-12)
    archive_x = Vector{Vector{Float64}}()
    used_starts = Vector{Vector{Float64}}()
    native_elapsed = archive_elapsed = 0.0
    total_iterations = total_nfev = total_ngev = failures = time_limited_runs = 0
    runs = groups = input_candidates = 0
    base_seed = 20260210 + 100_000 * (block - 1)
    pipeline_started = time_ns()
    deadline = pipeline_started + UInt64(round(Int, budget * 1e9))
    solver_deadline = deadline - UInt64(round(Int, reserve * 1e9))

    function execute!(x0, weight, seed, remaining)
        stats = GeneralDescent!(n, m, copy(x0);
            ref_policy=:max, M=10, w0=weight, iprint=false, maxiter=20_000,
            epsopt=1e-5, weight_update=:uniform_admissible,
            weight_acceptance=:descent, step2_mode=:reference,
            step3_mode=:nonmonotone, split_alpha=0.0,
            rng=MersenneTwister(seed), collect=true,
            collect_filter_style=:during, collect_archive_mode=:incremental_output,
            collect_alpha=1e-3, collect_atol=1e-12, collect_metric=:component_span,
            collect_separation_rule=:paper_existing_archive,
            collect_prescreen_separation=true,
            collect_grad_gate=true, collect_lambda=1e-2,
            collect_gate_mode=:relative_local, collect_on_weight_change=true,
            force_collect_requires_novelty=true, always_collect_final=true,
            pc_check=true, pc_sigma=1e-1, pc_tau=1e-2,
            pc_tau_mode=:relative_grad_scale2, pc_maxiter=2000,
            pc_decision_rule=:norm_certificate,
            time_limit=max(remaining, 1e-6))[3]
        rows = archive_rows(problem, stats.nd_x, n, m)
        started = time_ns()
        for row in rows
            push!(archive_x, Float64.(row.point))
            SDProject.add_to_nd_archive!(archive, Float64.(row.reported_f))
        end
        archive_elapsed += (time_ns() - started) / 1e9
        input_candidates += length(rows)
        native_elapsed += Float64(stats.total_time)
        total_iterations += stats.outiter
        total_nfev += stats.nfev
        total_ngev += stats.ngev
        failures += stats.inform < 0
        time_limited_runs += stats.inform == 3
        runs += 1
    end

    while time_ns() < solver_deadline
        groups += 1
        start_seed = base_seed + groups - 1
        x0 = groups <= 5 ? paired_starts[groups] : inip(problem, start_seed)[3]
        push!(used_starts, Float64.(x0))
        weights = simplex_weights(m, 6, start_seed + 31_337 + 1000m)
        for (weight_index, weight) in enumerate(weights)
            now_ns = time_ns()
            now_ns >= solver_deadline && break
            remaining = Float64(solver_deadline - now_ns) / 1e9
            execute!(x0, weight,
                20261107 + 10_000_000block + 10_000groups + weight_index,
                remaining)
        end
    end
    pipeline_elapsed = (time_ns() - pipeline_started) / 1e9

    active = findall(archive.active)
    final_f = archive.points[active]
    final_x = archive_x[active]

    @assert input_candidates == length(archive.points) == length(archive_x)
    write_rows(joinpath(output_dir, "used_starts.csv"), used_starts)
    write_rows(joinpath(output_dir, "raw_points.csv"), final_x)
    write_rows(joinpath(output_dir, "raw_solver_objectives.csv"), final_f)
    return (; internal=pipeline_elapsed, iterations=total_iterations, trajectories=runs,
            successes=runs-failures, solver_seconds=native_elapsed,
            archive_seconds=archive_elapsed, time_limited_runs,
            nfev=total_nfev, ngev=total_ngev, reason="time_limit")
end
