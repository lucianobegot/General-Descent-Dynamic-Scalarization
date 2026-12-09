# Evaluate the model expression exposed by gurobipy after optimization.
# ObjVal is different from this retrieval on some Gurobi 12.0.3 QPs.
function gurobi_expression_value(lib, model, nvars)
    count = Ref{Cint}()
    getq = Libdl.dlsym(lib, :GRBgetq)
    check_gurobi(ccall(getq, Cint, (Ptr{Cvoid}, Ref{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}),
                     model, count, C_NULL, C_NULL, C_NULL), "count quadratic terms")
    row, col = Vector{Cint}(undef, count[]), Vector{Cint}(undef, count[])
    coefficients = Vector{Cdouble}(undef, count[])
    check_gurobi(ccall(getq, Cint, (Ptr{Cvoid}, Ref{Cint}, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}),
                     model, count, row, col, coefficients), "retrieve quadratic terms")
    solution, linear = zeros(nvars), zeros(nvars)
    for (attribute, values) in (("X", solution), ("Obj", linear))
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBgetdblattrarray), Cint,
                         (Ptr{Cvoid}, Cstring, Cint, Cint, Ptr{Cdouble}), model, attribute,
                         0, nvars, values), attribute)
    end
    constant = Ref{Cdouble}()
    check_gurobi(ccall(Libdl.dlsym(lib, :GRBgetdblattr), Cint,
                     (Ptr{Cvoid}, Cstring, Ref{Cdouble}), model, "ObjCon", constant), "objective constant")
    value = constant[]
    for i in eachindex(linear)
        value += linear[i] * solution[i]
    end
    for i in eachindex(coefficients)
        value += coefficients[i] * solution[row[i] + 1] * solution[col[i] + 1]
    end
    return value
end

using Libdl

struct GurobiSession
    library::Ptr{Cvoid}
    env::Ptr{Cvoid}
    version::NTuple{3,Int}
end

function check_gurobi(code, operation)
    iszero(code) || error("Gurobi $operation failed (code $code)")
end

function GurobiSession(path::AbstractString)
    library = Libdl.dlopen(path)
    env = Ref{Ptr{Cvoid}}(C_NULL)
    try
        major, minor, technical = Ref{Cint}(), Ref{Cint}(), Ref{Cint}()
        ccall(Libdl.dlsym(library, :GRBversion), Cvoid,
              (Ref{Cint}, Ref{Cint}, Ref{Cint}), major, minor, technical)
        check_gurobi(ccall(Libdl.dlsym(library, :GRBemptyenv), Cint,
                          (Ref{Ptr{Cvoid}},), env), "empty environment")
        for (parameter, value) in (("OutputFlag", 0), ("Threads", 1), ("Method", 1))
            check_gurobi(ccall(Libdl.dlsym(library, :GRBsetintparam), Cint,
                              (Ptr{Cvoid}, Cstring, Cint), env[], parameter, value), parameter)
        end
        check_gurobi(ccall(Libdl.dlsym(library, :GRBstartenv), Cint,
                          (Ptr{Cvoid},), env[]), "license/environment startup")
        return GurobiSession(library, env[], Int.((major[], minor[], technical[])))
    catch
        if env[] != C_NULL
            ccall(Libdl.dlsym(library, :GRBfreeenv), Cvoid, (Ptr{Cvoid},), env[])
        end
        Libdl.dlclose(library)
        rethrow()
    end
end

function Base.close(solver::GurobiSession)
    ccall(Libdl.dlsym(solver.library, :GRBfreeenv), Cvoid, (Ptr{Cvoid},), solver.env)
    Libdl.dlclose(solver.library)
end

function gurobi_direction(solver::GurobiSession, J, x; bb_scale=nothing)
    # Same (z, beta) model as upstream: beta + ||z - x||²/2,
    # with J*(z-x) <= beta and beta <= 0.
    lib = solver.library
    n = length(x)
    model = Ref{Ptr{Cvoid}}(C_NULL)
    linear = vcat(-x, 1.0)
    lower = fill(-1e100, n + 1)
    upper = vcat(fill(1e100, n), 0.0)
    indices = Cint.(0:n)
    diagonal = fill(0.5, n)
    start = vcat(x, 0.0)
    try
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBnewmodel), Cint,
            (Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Cstring, Cint, Ptr{Cdouble}, Ptr{Cdouble},
             Ptr{Cdouble}, Ptr{Cchar}, Ptr{Cstring}),
            solver.env, model, "FD steepest descent", n + 1, linear, lower, upper,
            C_NULL, C_NULL), "new QP")
        p = model[]
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBaddqpterms), Cint,
            (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}),
            p, n, indices, indices, diagonal), "quadratic objective")
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBsetdblattr), Cint,
            (Ptr{Cvoid}, Cstring, Cdouble), p, "ObjCon", 0.5 * dot(x, x)), "objective constant")
        for i in axes(J, 1)
            row = view(J, i, :)
            scale = bb_scale === nothing ? 1.0 : bb_scale[i]
            values = vcat(row ./ scale, -1.0)
            check_gurobi(ccall(Libdl.dlsym(lib, :GRBaddconstr), Cint,
                (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cdouble}, Cchar, Cdouble, Cstring),
                p, n + 1, indices, values, Cchar('<'), dot(row, x) / scale, "gradient"), "gradient constraint")
        end
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBupdatemodel), Cint, (Ptr{Cvoid},), p), "model update")
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBsetdblattrarray), Cint,
            (Ptr{Cvoid}, Cstring, Cint, Cint, Ptr{Cdouble}), p, "Start", 0, n + 1, start), "start")
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBoptimize), Cint, (Ptr{Cvoid},), p), "optimization")
        status, theta = Ref{Cint}(), Ref{Cdouble}()
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBgetintattr), Cint,
            (Ptr{Cvoid}, Cstring, Ref{Cint}), p, "Status", status), "QP status")
        status[] == 2 || error("FD QP failed to reach OPTIMAL (Gurobi status $(status[]))")
        z = zeros(n)
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBgetdblattrarray), Cint,
            (Ptr{Cvoid}, Cstring, Cint, Cint, Ptr{Cdouble}), p, "X", 0, n, z), "QP solution")
        check_gurobi(ccall(Libdl.dlsym(lib, :GRBgetdblattr), Cint,
            (Ptr{Cvoid}, Cstring, Ref{Cdouble}), p, "ObjVal", theta), "QP objective")
        return z - x, gurobi_expression_value(lib, p, n + 1)
    finally
        if model[] != C_NULL
            ccall(Libdl.dlsym(lib, :GRBfreemodel), Cvoid, (Ptr{Cvoid},), model[])
        end
    end
end
