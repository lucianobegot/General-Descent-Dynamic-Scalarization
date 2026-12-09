using DelimitedFiles, JSON, LinearAlgebra
BLAS.set_num_threads(1)
Threads.nthreads() == 1 || error("Use one Julia thread")
include("FrontDescent.jl")
using .FrontDescent.SDProject
include(joinpath(@__DIR__, "..", "experiment_tools.jl"))
include("gd_time.jl")

const FD = FrontDescent
const GUROBI = Ref{Union{Nothing,FD.GurobiSession}}(nothing)
const WARMED = Set{Tuple{String,String}}()

read_rows(path) = [collect(row) for row in eachrow(readdlm(path, ',', Float64))]

function write_rows(path, rows)
    open(path, "w") do stream
        for row in rows
            println(stream, join(row, ','))
        end
    end
end

function run_method(job)
    name, method, output = job["problem"], job["method"], job["output"]
    start_path = job["starts"]
    budget, reserve = Float64(job["budget"]), Float64(job["reserve"])
    problem = FD.FDProblem(name)
    key = (name, method)
    if method == "GD"
        if key ∉ WARMED
            mktempdir() do tmp
                run_gd(name, job["block"], 3.0, start_path, tmp, reserve)
            end
            push!(WARMED, key)
        end
        return run_gd(name, job["block"], budget, start_path, output, reserve)
    end

    if problem.m > 2 && GUROBI[] === nothing
        path = get(ENV, "FD_GUROBI_LIB", "")
        isempty(path) && error("Set FD_GUROBI_LIB to the Gurobi 12.0.3 library for three-objective FD runs")
        GUROBI[] = FD.GurobiSession(path)
        GUROBI[].version == (12, 0, 3) || error("The paper protocol requires Gurobi 12.0.3")
    end
    solver = problem.m > 2 ? GUROBI[] : nothing
    search = method == "FD_SD_JL" ? FD.fd_sd : FD.fd_bb
    starts = read_rows(start_path)
    values = [FD.objectives(problem, x) for x in starts]
    if key ∉ WARMED
        search(problem, starts, values; iterations=1, solver)
        search(problem, starts, values; seconds=0.005, solver)
        push!(WARMED, key)
    end
    run = search(problem, starts, values; seconds=budget-reserve, solver)
    write_rows(joinpath(output, "raw_points.csv"), [p.x for p in run.archive])
    write_rows(joinpath(output, "raw_solver_objectives.csv"), [p.f for p in run.archive])
    write_rows(joinpath(output, "used_starts.csv"), starts)
    return (; internal=run.seconds, iterations=run.iterations, hv_calls=run.stats.hv_calls,
            hv_seconds=run.stats.hv_seconds, qp_solves=run.stats.qp_solves,
            reason=run.stopping_reason)
end

function recompute(job)
    problem = FD.FDProblem(job["problem"])
    points = read_rows(job["points"])
    FD.objectives(problem, first(points))
    started = time_ns()
    values = [FD.objectives(problem, x) for x in points]
    seconds = (time_ns() - started) / 1e9
    write_rows(job["values"], values)
    return (; seconds, problem.n, problem.m)
end

println("READY")
flush(stdout)
try
    for line in eachline(stdin)
        command, payload = split(line, '\t'; limit=2)
        job = JSON.parse(payload)
        answer = command == "RUN" ? run_method(job) : recompute(job)
        println("RESULT\t", JSON.json(answer))
        flush(stdout)
    end
finally
    GUROBI[] === nothing || close(GUROBI[])
end
