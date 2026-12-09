module FrontDescent

using LinearAlgebra

include("gurobi_direction.jl")

const GD_SOURCE = normpath(joinpath(@__DIR__, "..", "src"))
include(joinpath(GD_SOURCE, "SDProject.jl"))
using .SDProject

const CORE_PROBLEMS = ("AP1", "AP2", "AP3", "AP4", "BK1", "DGO1M", "DGO2", "Far1",
                       "FF1", "IKK1", "JOS1", "MHHM2", "MLF1", "MOP2", "MOP3",
                       "MOP5", "MOP7", "SLCDT2", "SP1")
const THETA_TOL = -1e-7
const CROWDING_QUANTILE = 0.95
const ARMIJO = 1e-4
const REDUCTION = 0.5
const MIN_STEP = 1e-7
include("bb_scaling.jl")

struct FDProblem
    name::String
    n::Int
    m::Int
    function FDProblem(name)
        name in CORE_PROBLEMS || throw(ArgumentError("Problem outside the analytical core: $name"))
        n, m, _, _, _, _, _, _ = SDProject.inip(name, 1)
        new(name, n, m)
    end
end

function objectives(problem::FDProblem, x)
    SDProject.PROBLEM = problem.name
    return [SDProject.evalf(problem.n, x, i) for i in 1:problem.m]
end

function jacobian(problem::FDProblem, x)
    SDProject.PROBLEM = problem.name
    J = Matrix{Float64}(undef, problem.m, problem.n)
    for i in 1:problem.m
        row = zeros(problem.n)
        SDProject.evalg!(problem.n, x, row, i)
        J[i, :] .= row
    end
    return J
end

struct FDPoint{Scale}
    x::Vector{Float64}
    f::Vector{Float64}
    d::Vector{Float64}
    theta::Float64
    bb_scale::Scale
end

mutable struct FDStats
    directions::Int
    qp_solves::Int
    jacobians::Int
    trials::Int
    hv_calls::Int
    hv_seconds::Float64
end
FDStats() = FDStats(0, 0, 0, 0, 0, 0.0)

struct Trace
    events::Vector{NamedTuple}
end
Trace() = Trace(NamedTuple[])
record!(::Nothing, event; fields...) = nothing
record!(trace::Trace, event; fields...) = push!(trace.events, (; event, fields...))
matrix_rows(A) = [collect(row) for row in eachrow(A)]
front_values(archive) = [p.f for p in archive]

function steepest_direction(J, x, solver, stats, trace; bb_scale=nothing)
    all(isfinite, J) || error("Nonfinite FD Jacobian")
    m = size(J, 1)
    stats.directions += 1
    gradients = bb_scale === nothing || m > 2 ? J : J ./ bb_scale
    if m == 1
        d = -vec(gradients)
        theta = -0.5 * norm(d)^2
    elseif m == 2
        a, b = view(gradients, 1, :), view(gradients, 2, :)
        ab, aa = dot(a, b), norm(a)^2
        if ab >= aa
            weight = 1.0
        else
            bb = norm(b)^2
            weight = ab >= bb ? 0.0 : (bb - ab) / (aa - 2ab + bb)
        end
        d = -(weight * a + (1 - weight) * b)
        theta = maximum(gradients * d) + 0.5 * norm(d)^2
    else
        solver === nothing && error("Gurobi is required for $m objectives")
        stats.qp_solves += 1
        d, theta = gurobi_direction(solver, J, x; bb_scale)
    end
    all(isfinite, d) && isfinite(theta) || error("Nonfinite FD direction")
    if trace !== nothing
        solver_name = bb_scale === nothing ? "_direction_solver" : "_FD_BB__bb_direction_solver"
        record!(trace, "direction"; solver=solver_name, x, jacobian=matrix_rows(J),
                direction=d, theta, bb_scale)
    end
    return d, theta
end

function get_jacobian(problem, x, stats)
    stats.jacobians += 1
    return jacobian(problem, x)
end

weakly_dominates(a, b) = all(a[i] <= b[i] for i in eachindex(a, b))
dominates(a, b) = weakly_dominates(a, b) && any(a[i] < b[i] for i in eachindex(a, b))

function initial_mask(values)
    # NSMA tests each row against the first representative of each distinct
    # objective vector, excluding the row itself. An equal earlier row wins.
    unique_rows = unique(i -> Tuple(values[i]), eachindex(values))
    return [!any(j -> j != i && weakly_dominates(values[j], values[i]), unique_rows)
            for i in eachindex(values)]
end

function is_dominated(f, archive, trace)
    answer = any(p -> dominates(p.f, f), archive)
    if trace !== nothing
        record!(trace, "exists_dominating_point"; inputs=(f, front_values(archive)), result=answer)
    end
    return answer
end

function insertion_mask(archive, f, trace)
    # The upstream insertion removes old points weakly dominated by the new one.
    keep = [!weakly_dominates(f, point.f) for point in archive]
    if trace !== nothing
        record!(trace, "fast_non_dominated_filter"; inputs=(front_values(archive), [f]), result=keep)
    end
    return keep
end

function insert_point!(archive, keep, x, f, d, theta, bb_scale)
    deleteat!(archive, findall(!, keep))
    push!(archive, FDPoint(x, f, d, theta, bb_scale))
    return archive
end

include("archive_operators.jl")

function crowding_distance(archive)
    count = length(archive)
    count <= 2 && return fill(Inf, count)
    distinct = distinct_indices(archive)
    m = length(first(archive).f)
    distance = zeros(count)
    for j in 1:m
        indices = sort(distinct; by=i -> archive[i].f[j])
        values = [archive[i].f[j] for i in indices]
        span = values[end] - values[1]
        iszero(span) && continue
        for k in eachindex(indices)
            before = k == 1 ? Inf : (values[k] - values[k - 1]) / span
            after = k == length(indices) ? Inf : (values[k + 1] - values[k]) / span
            distance[indices[k]] += before + after
        end
    end
    return distance / m
end

include("numpy_order.jl")

function processing_order(archive)
    crowding = crowding_distance(archive)
    finite = filter(isfinite, crowding)
    threshold = isempty(finite) ? Inf : numpy_linear_quantile(finite, CROWDING_QUANTILE)
    first_position = argmin([p.theta for p in archive])
    by_crowding = reverse(numpy_argsort(crowding))
    order = vcat(first_position, filter(!=(first_position), by_crowding))
    return order, crowding, threshold
end

function proper_subsets(m)
    singles = [[i] for i in 1:m]
    # The analytical core is limited to two or three objectives.
    return m == 3 ? vcat(singles, [[1, 2], [1, 3], [2, 3]]) : singles
end

function line_search(problem, x, f, d, theta, archive, stats, trace; refine)
    step = 1.0
    count = 0
    trials = trace === nothing ? nothing : NamedTuple[]
    while true
        candidate = x + step * d
        values = objectives(problem, candidate)
        all(isfinite, values) || fill!(values, Inf)
        count += 1
        stats.trials += 1
        if trials !== nothing
            push!(trials, (; x=candidate, f=values, alpha=step))
        end
        rejected = !all(isfinite, values) || if refine
            any(values .>= f .+ (ARMIJO * step * theta))
        else
            # The official front search uses all objectives and theta=0.
            any(p -> weakly_dominates(p.f, values), archive)
        end
        if !rejected || step <= MIN_STEP
            result = step > MIN_STEP ? (candidate, values, step, count) : (nothing, nothing, 0.0, count)
            if trace !== nothing
                reference = refine ? f : front_values(archive)
                name = refine ? "_single_point_line_search" : "_line_search"
                record!(trace, "line_search"; name, x, direction=d, theta, reference, trials, result)
            end
            return result
        end
        step *= REDUCTION
    end
end

function monitor_hv(previous, current)
    old, new = front_values(previous), front_values(current)
    reference = [max(maximum(f[j] for f in old), maximum(f[j] for f in new))
                 for j in eachindex(first(old))]
    before = sweep_hypervolume(old, reference)
    after = sweep_hypervolume(new, reference)
    return before < 1e-6 || (length(old) == 1 && length(new) > 1) ? Inf : (after - before) / before
end

fd_sd(problem, starts, values; kwargs...) = fd_search(problem, starts, values; use_bb=false, kwargs...)
fd_bb(problem, starts, values; kwargs...) = fd_search(problem, starts, values; use_bb=true, kwargs...)

function fd_search(problem, starts, values; use_bb, iterations=nothing, seconds=nothing,
                   solver=nothing, trace=nothing)
    (iterations === nothing) != (seconds === nothing) || error("Choose an iteration limit or a time limit")
    iterations !== nothing && iterations <= 0 && error("The iteration limit must be positive")
    seconds !== nothing && !(isfinite(seconds) && seconds > 0) && error("Invalid time limit")
    stats = FDStats()
    started = time_ns()
    expired() = seconds !== nothing && (time_ns() - started) / 1e9 >= seconds
    new_scale() = use_bb ? ones(problem.m) : nothing
    archive = FDPoint{typeof(new_scale())}[]
    for i in findall(initial_mask(values))
        x, f = starts[i], values[i]
        d, theta = steepest_direction(get_jacobian(problem, x, stats), x, solver, stats, trace)
        push!(archive, FDPoint(x, f, d, theta, new_scale()))
    end
    subsets = proper_subsets(problem.m)
    completed = 0
    J = nothing
    guard_ikk1 = problem.name == "IKK1"
    while !expired() && (iterations === nothing || completed < iterations)
        previous = copy(archive)
        order, crowding, threshold = processing_order(previous)
        if trace !== nothing
            record!(trace, "point_order"; order=order .- 1, crowding, threshold)
        end
        for (position, index) in enumerate(order)
            record!(trace, "point_visit"; index=position - 1)
            expired() && break
            p = previous[index]
            is_dominated(p.f, archive, trace) && continue
            x, f = p.x, p.f
            guard_ikk1 && (J = nothing)
            record!(trace, "point_selected"; index=position - 1, x, f, bb_scale=p.bb_scale)

            if p.theta < THETA_TOL && !expired()
                direction = p.d
                slope = p.theta - 0.5 * norm(p.d)^2
                if use_bb
                    current_J = get_jacobian(problem, x, stats)
                    guard_ikk1 && (J = current_J)
                    bb_d, bb_theta = steepest_direction(current_J, x, solver, stats, trace; bb_scale=p.bb_scale)
                    bb_slope = maximum(current_J * bb_d)
                    if use_bb_direction(bb_theta, bb_slope, bb_d, p.d)
                        direction, slope = bb_d, bb_slope
                    end
                end
                if !expired()
                    next_x, next_f, _, _ = line_search(problem, x, f, direction, slope, archive, stats, trace; refine=true)
                    if !expired() && next_x !== nothing
                        keep = insertion_mask(archive, next_f, trace)
                        next_J = get_jacobian(problem, next_x, stats)
                        d, theta = steepest_direction(next_J, next_x, solver, stats, trace)
                        scale = use_bb ? bb_scales(x, next_x, current_J, next_J) : nothing
                        insert_point!(archive, keep, next_x, next_f, d, theta, scale)
                        x, f, J = next_x, next_f, next_J
                    end
                end
            elseif !expired()
                J = get_jacobian(problem, x, stats)
            end

            if guard_ikk1 && J === nothing && !expired()
                J = get_jacobian(problem, x, stats)
            end

            for subset in subsets
                (expired() || is_dominated(f, archive, trace) || crowding[index] < threshold) && break
                if trace !== nothing
                    record!(trace, "subset"; objectives=subset .- 1, x)
                end
                J === nothing && error("Official FD uses J_p before assignment")
                d, theta = steepest_direction(J[subset, :], x, solver, stats, trace)
                if !expired() && theta < THETA_TOL
                    next_x, next_f, _, _ = line_search(problem, x, f, d, 0.0, archive, stats, trace; refine=false)
                    if !expired() && next_x !== nothing
                        keep = insertion_mask(archive, next_f, trace)
                        next_J = get_jacobian(problem, next_x, stats)
                        next_d, next_theta = steepest_direction(next_J, next_x, solver, stats, trace)
                        insert_point!(archive, keep, next_x, next_f, next_d, next_theta, new_scale())
                    end
                end
            end
        end
        if trace !== nothing
            memory = use_bb ? (; alpha_list=[p.bb_scale for p in archive]) : (;)
            record!(trace, "archive"; points=[p.x for p in archive], objectives=front_values(archive),
                    direction=[p.d for p in archive], theta=[p.theta for p in archive], memory)
        end
        hv_started = time_ns()
        hv = monitor_hv(previous, archive)
        stats.hv_seconds += (time_ns() - hv_started) / 1e9
        stats.hv_calls += 1
        completed += 1
        record!(trace, "hypervolume"; iteration=completed, relative_difference=hv)
    end
    return (; archive, iterations=completed, stats, seconds=(time_ns() - started) / 1e9,
            stopping_reason=seconds === nothing ? "iteration_limit" : "time_limit")
end

end # module
