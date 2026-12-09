using Test
using Random
using LinearAlgebra
using SDProject
include(joinpath(@__DIR__, "..", "experiment_tools.jl"))

@testset "Simplex weights" begin
    weights = simplex_weights(3, 5, 123)
    @test length(weights) == 5
    @test all(w -> all(w .>= 0) && isapprox(sum(w), 1.0), weights)
    @test weights == simplex_weights(3, 5, 123)
end

@testset "Persistent archive" begin
    points = [[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [1.0, 2.0]]
    state = PersistentNDArchive(Float64, 2)
    for point in points
        add_to_nd_archive!(state, point)
    end
    @test active_archive(state) == [[1.0, 2.0], [2.0, 1.0]]
    @test sequential_nondominated_indices(points) == [1, 2]

    rng = MersenneTwister(42)
    random_points = [rand(rng, 3) for _ in 1:100]
    reference = Vector{Vector{Float64}}()
    for point in random_points
        blocked = any(old -> all(old .<= point) || all(abs.(old .- point) .<= 1e-12), reference)
        blocked && continue
        filter!(old -> !all(point .<= old), reference)
        push!(reference, point)
    end
    fast = random_points[sequential_nondominated_indices(random_points)]
    @test Set(Tuple.(fast)) == Set(Tuple.(reference))
end

@testset "Three methods" begin
    for method in (:GD, :SD, :SDNM)
        result = run_case(method, "AP2", 1;
            nstarts=1, nweights=1, sd_runs=1, maxiter=1)
        @test result.runs == 1
        @test result.converged + result.iteration_limits + result.failures == 1
        @test all(point -> all(isfinite, point), result.f)
        @test all(length(point) == 2 for point in result.f)
    end
end

@testset "Representative domains" begin
    for problem in ("DTLZ2_M5", "DTLZ3_M10")
        result = run_case(:GD, problem, 1;
            nstarts=1, nweights=1, maxiter=1)
        @test result.runs == 1
        @test all(point -> all(isfinite, point), result.f)
        @test all(length(point) == result.m for point in result.f)
    end
end

@testset "Corrected protocol" begin
    project_simplex(v) = begin
        u = sort(v; rev=true)
        c = cumsum(u) .- 1
        k = findlast(u .> c ./ (1:length(u)))
        max.(v .- c[k] / k, 0)
    end

    accepted = SDProject._gd_pareto_check([1.0 -1.0], project_simplex;
        tau=1e-2, relative=true, maxiter=0, decision_rule=:norm_certificate)
    rejected = SDProject._gd_pareto_check([1.0 3.0], project_simplex;
        tau=1e-2, relative=true, maxiter=0, decision_rule=:norm_certificate)
    @test accepted.status == :accepted && accepted.certified
    @test rejected.status == :rejected && !rejected.certified

    J = [1.0 3.0]
    _, _, info = SDProject.evalSD!(1, 2, zeros(1), zeros(2), J;
        deadline_ns=UInt64(0))
    @test info == -2

    @test SDProject._gd_paper_separation_too_close([[1.0, 2.0]],
        [1.0005, 2.0005], COLLECTION_SEPARATION)
    @test !SDProject._gd_paper_separation_too_close([[1.0, 2.0]],
        [1.002, 2.0], COLLECTION_SEPARATION)
    @test SDProject._gd_relative_collection_gate(1e-3, 1.0,
        COLLECTION_GATE) == (true, 1e-3)

    SDProject.PROBLEM = "AP2"
    n, m, x0, _, _, _, _, _ = inip("AP2", 20261126)
    _, sd = SteepestDescent!(n, m, copy(x0); epsopt=SD_TOL,
        stop_measure=:direction_norm, maxiter=1, scaleF=false, iprint=false)
    _, sdnm = SteepestDescentNonMonotone!(n, m, copy(x0); epsopt=SD_TOL,
        stop_measure=:direction_norm, maxiter=1, scaleF=false, iprint=false)
    @test sd.stop_measure == :direction_norm
    @test sdnm.stop_measure == :direction_norm
    @test sd.stop_value == sd.direction_norm
    @test sdnm.stop_value == sdnm.direction_norm

    _, _, gd = GeneralDescent!(n, m, copy(x0); collect=true,
        iprint=false, maxiter=1, rng=MersenneTwister(8))
    @test gd.collect_archive_mode == :incremental_output
    @test gd.collect_separation_rule == :paper_existing_archive
    @test gd.collect_gate_mode == :relative_local
    @test gd.pc_decision_rule == :norm_certificate
    @test gd.force_collect_requires_novelty
end

@testset "All campaign problems initialize" begin
    problems = [
        "AP2", "AP3", "BK1", "DGO1M", "DGO2", "Far1", "FF1", "JOS1",
        "MOP2", "MOP3", "QV1", "SP1", "ZDT2", "MLF1", "AP1", "AP4",
        "FDS", "IKK1", "LTDZ", "MHHM2", "MOP5", "MGH16", "MGH33",
        "ZLT1", "MOP7", "SLCDT2", "UF8", "UF10", "DTLZ2_M5",
        "DTLZ3_M5", "DTLZ4_M5", "DTLZ7_M5", "DTLZ3_M10",
    ]
    for problem in problems
        SDProject.PROBLEM = problem
        n, m, x, _, _, _, _, _ = inip(problem, 20260210)
        values = [SDProject.evalf(n, x, i) for i in 1:m]
        @test length(x) == n
        @test all(isfinite, values)
    end
end
