"""
    evalSD!(n::Int, m::Int, d::Vector{T}, lambda::Vector{T}, JF::Matrix{T}) 
        -> (d::Vector{T}, lambda::Vector{T}, info::Int)

Compute the steepest descent direction for a multiobjective optimization problem.
This function provides both a closed-form solution for m=2 and a general QP-based 
formulation for m>2 using RipQP.

# Description
Given the Jacobian matrix `JF` of all objective gradients stacked by rows, this function
computes the descent direction `d` and the associated Lagrange multipliers `lambda`
by solving the (dual) subproblem:

    minimize  0.5 * || Σ λᵢ ∇fᵢ ||²
    subject to λᵢ ≥ 0,  Σ λᵢ = 1

# Arguments
- `n`       : number of variables
- `m`       : number of objectives
- `d`       : output vector (direction)
- `lambda`  : output vector (Lagrange multipliers)
- `JF`      : mxn matrix whose rows are ∇fᵢ(x)'

# Returns
A tuple `(d, lambda, info)` where:
- `d`       : steepest descent direction
- `lambda`  : optimal multipliers
- `info`    : termination flag
    - `1` : success
    - `-1`: solver or numerical issue
"""

# Last-resort deterministic solve used only after the primary QP and the
# Float64 face refinement both fail.  With at most ten objectives in the
# paper, exhaustive face enumeration is finite (at most 1023 faces).
function _evalSD_high_precision_faces!(d::Vector{T}, lambda::Vector{T},
                                       JF::Matrix{T};
                                       deadline_ns::Union{Nothing,UInt64}=nothing) where {T<:AbstractFloat}
    deadline_ns !== nothing && time_ns() >= deadline_ns && return false
    m, n = size(JF)
    m <= 12 || return false
    all(isfinite, JF) || return false
    result = setprecision(BigFloat, 256) do
        Jbig = BigFloat.(JF)
        gradient_scale = maximum(abs, Jbig)
        if iszero(gradient_scale)
            return (fill(one(BigFloat) / BigFloat(m), m), zeros(BigFloat, n), zero(BigFloat))
        end
        Sbig = Jbig ./ gradient_scale
        Hbig = Sbig * transpose(Sbig)
        best_q = BigFloat(Inf)
        best_w = zeros(BigFloat, m)
        feasibility_tolerance = BigFloat("1e-50")
        for mask in 1:(1 << m) - 1
            deadline_ns !== nothing && time_ns() >= deadline_ns && return nothing
            ids = findall(i -> !iszero(mask & (1 << (i - 1))), 1:m)
            k = length(ids)
            K = [Hbig[ids, ids] ones(BigFloat, k);
                 ones(BigFloat, 1, k) zeros(BigFloat, 1, 1)]
            rhs = [zeros(BigFloat, k); one(BigFloat)]
            solution = try
                K \ rhs
            catch
                nothing
            end
            solution === nothing && continue
            weights = view(solution, 1:k)
            minimum(weights) >= -feasibility_tolerance || continue
            candidate = zeros(BigFloat, m)
            candidate[ids] .= max.(weights, zero(BigFloat))
            total = sum(candidate)
            total > zero(BigFloat) || continue
            candidate ./= total
            q = dot(candidate, Hbig * candidate) / BigFloat(2)
            if q < best_q
                best_q = q
                best_w .= candidate
            end
        end
        isfinite(best_q) || return nothing
        direction = -transpose(Jbig) * best_w
        slopes = Jbig * direction
        (best_w, direction, maximum(slopes))
    end
    result === nothing && return false
    weights_big, direction_big, max_slope_big = result
    lambda .= T.(weights_big)
    d .= T.(direction_big)
    all(isfinite, lambda) && all(isfinite, d) || return false
    max_slope_big < zero(BigFloat) && return true
    return norm(d) <= eps(T)^(one(T) / T(3))
end

# Deterministic safeguard for the paper's problems (at most ten objectives).
# It is invoked only when RipQP reports success but returns a non-descent
# direction near criticality. Enumerating every simplex face also covers
# singular faces and leaves ordinary trajectories unchanged.
function _evalSD_face_refinement!(d::Vector{T}, lambda::Vector{T},
                                  JF::Matrix{T};
                                  deadline_ns::Union{Nothing,UInt64}=nothing) where {T<:AbstractFloat}
    deadline_ns !== nothing && time_ns() >= deadline_ns && return false
    m, _ = size(JF)
    m <= 12 || return false
    gradient_scale = maximum(abs, JF)
    isfinite(gradient_scale) || return false
    if iszero(gradient_scale)
        fill!(lambda, one(T) / T(m))
        fill!(d, zero(T))
        return true
    end
    # Scale before forming the Gram matrix.  Computing JF*JF' first can
    # overflow on otherwise finite benchmark gradients, which defeats the
    # numerical recovery precisely when it is needed.
    scaled_JF = JF ./ gradient_scale
    Q = Matrix(Symmetric(scaled_JF * transpose(scaled_JF)))
    qscale = maximum(abs, Q)
    if iszero(qscale)
        fill!(lambda, one(T) / T(m))
        fill!(d, zero(T))
        return true
    end
    H = Q ./ qscale
    best_q = T(Inf)
    best_w = zeros(T, m)
    candidate = zeros(T, m)
    residual_tolerance = sqrt(eps(T))
    weight_tolerance = eps(T)^(T(2) / T(3))
    for mask in 1:(1 << m) - 1
        deadline_ns !== nothing && time_ns() >= deadline_ns && return false
        ids = findall(i -> !iszero(mask & (1 << (i - 1))), 1:m)
        k = length(ids)
        K = [H[ids, ids] ones(T, k); ones(T, 1, k) zeros(T, 1, 1)]
        rhs = [zeros(T, k); one(T)]
        solution = pinv(K) * rhs
        all(isfinite, solution) || continue
        residual = norm(K * solution - rhs, Inf)
        residual <= residual_tolerance * max(one(T), opnorm(K, Inf) * norm(solution, Inf)) || continue
        minimum(view(solution, 1:k)) >= -weight_tolerance || continue
        fill!(candidate, zero(T))
        candidate[ids] .= max.(view(solution, 1:k), zero(T))
        total = sum(candidate)
        isfinite(total) && total > zero(T) || continue
        candidate ./= total
        q = dot(candidate, H * candidate) / T(2)
        if isfinite(q) && q < best_q
            best_q = q
            best_w .= candidate
        end
    end
    isfinite(best_q) || return false
    lambda .= best_w
    # Refine only the selected active face at higher precision.  This path is
    # reached solely after the primary QP solve failed or returned an invalid
    # direction.  It removes enough error from nearly singular KKT systems to
    # preserve the theoretical sign of very small directional derivatives.
    support = findall(weight -> weight > weight_tolerance, best_w)
    if !isempty(support)
        refined = setprecision(BigFloat, 256) do
            Sbig = BigFloat.(scaled_JF[support, :])
            Hbig = Sbig * transpose(Sbig)
            k = length(support)
            Kbig = [Hbig ones(BigFloat, k);
                    ones(BigFloat, 1, k) zeros(BigFloat, 1, 1)]
            rhsbig = [zeros(BigFloat, k); one(BigFloat)]
            solution = try
                Kbig \ rhsbig
            catch
                nothing
            end
            solution === nothing && return nothing
            weights = view(solution, 1:k)
            minimum(weights) >= -BigFloat("1e-50") || return nothing
            total = sum(weights)
            total > zero(BigFloat) || return nothing
            T.(weights ./ total)
        end
        if refined !== nothing
            fill!(lambda, zero(T))
            lambda[support] .= refined
        end
    end
    # When the normalized dual objective is at roundoff level, the convex
    # hull contains zero to working precision.  Returning an exact zero
    # direction avoids turning cancellation in JF' * lambda into a spurious
    # positive directional derivative.
    if best_q <= T(128) * eps(T)
        fill!(d, zero(T))
        return true
    end
    mul!(d, transpose(JF), -lambda)
    all(isfinite, d) && all(isfinite, lambda) || return false
    slopes = JF * d
    maximum(slopes) < zero(T) && return true
    # Near a Pareto-critical point, converting the active-set solution back
    # to Float64 can make a theoretically nonpositive slope slightly
    # positive.  Report the finite, nearly zero direction as a successful
    # subproblem solution and let the outer method apply its own stopping
    # tolerance.  This threshold is purely numerical and is stricter than the
    # 1e-5 stopping tolerance used in the experiments.
    near_zero = best_q <= T(1024) * eps(T) &&
                norm(d) <= eps(T)^(one(T) / T(3))
    near_zero && return true
    return _evalSD_high_precision_faces!(d, lambda, JF; deadline_ns=deadline_ns)
end

function evalSD!(n::Int, m::Int, d::Vector{T}, lambda::Vector{T}, JF::Matrix{T};
                 deadline_ns::Union{Nothing,UInt64}=nothing) where {T<:AbstractFloat}

    deadline_reached() = deadline_ns !== nothing && time_ns() >= deadline_ns
    deadline_reached() && return d, lambda, -2

    # ------------------------------------------------------------
    # Case m = 2 (explicit analytical solution)
    # ------------------------------------------------------------
    if m == 2
        inform = 1

        # Compute the distance between JF[1,:] and JF[2,:]
        b = norm(@views JF[1, :] .- JF[2, :])

        # Case: both gradients are (almost) equal
        if b <= MACHEPS12
            lambda[1], lambda[2] = ONE, ZERO
            @views d .= -JF[1, :]
            return d, lambda, inform
        end

        # Squared norms of the two gradients
        a1 = norm(@views JF[1, :])^2
        a2 = norm(@views JF[2, :])^2

        # Function values at the endpoints
        f0 = 0.5 * a2
        f1 = 0.5 * a1

        # Trial convex combination coefficient (avoid tuple from @views with comma)
        lambda_trial = (a2 - dot(view(JF, 1, :), view(JF, 2, :))) / (b^2)

        # Check if lambda_trial is outside [0,1]
        if lambda_trial <= ZERO || lambda_trial >= ONE
            if f1 <= f0
                lambda[1], lambda[2] = ONE, ZERO
                @views d .= -JF[1, :]
            else
                lambda[1], lambda[2] = ZERO, ONE
                @views @views d .= -JF[2, :]
            end
            return d, lambda, inform
        end

        # Evaluate function value at lambda_trial
        f_trial = 0.5 * norm(@views (lambda_trial * JF[1, :] .+ (ONE - lambda_trial) .* JF[2, :]))^2

        # Determine which case minimizes f
        i = argmin((f0, f1, f_trial))

        if i == 1
            lambda[1], lambda[2] = ZERO, ONE
            @views d .= -JF[2, :]
        elseif i == 2
            lambda[1], lambda[2] = ONE, ZERO
            @views d .= -JF[1, :]
        else
            lambda[1], lambda[2] = lambda_trial, ONE - lambda_trial
            @views d .= - (lambda[1] * JF[1, :] .+ lambda[2] * JF[2, :])
        end

        return d, lambda, inform
    end

    # ------------------------------------------------------------
    # General case m > 2 — Quadratic subproblem
    # ------------------------------------------------------------
    Q = Symmetric(JF * JF')
    q = zeros(T, m)            
    A = ones(T, 1, m)
    b = [ONE]
    lb = zeros(T, m)
    ub = fill(T(Inf), m)

    qp = QuadraticModel(q, tril(Q), A = A, lcon = b, ucon = b, lvar = lb, uvar = ub, c0 = ZERO)

    deadline_reached() && return d, lambda, -2
    if deadline_ns === nothing
        stats = ripqp(qp, display=false)
    else
        now_ns = time_ns()
        now_ns >= deadline_ns && return d, lambda, -2
        remaining = Float64(deadline_ns - now_ns) / 1.0e9
        stats = ripqp(qp, display=false,
                      itol=RipQP.InputTol(max_time=max(remaining, eps(Float64))))
    end
    lambda .= stats.solution

    # A time-limited QP is inconclusive.  In particular, do not start the
    # deterministic recovery after the enclosing GD deadline has expired.
    (stats.status == :max_time || deadline_reached()) && return d, lambda, -2

    solver_success = stats.status == :first_order || stats.status == :optimal

    # Compute direction d = -JF' * λ.  For the paper's problems (m <= 10),
    # the deterministic face refinement is also a recovery when RipQP fails.
    # It was already used when a nominally successful solve returned a
    # non-descent direction; extending it to solver failure changes no
    # successful solve and prevents isolated numerical failures near
    # stationarity.
    direction_valid = solver_success && all(isfinite, lambda)
    if direction_valid
        mul!(d, JF', -lambda)
        slopes = JF * d
        direction_valid = all(isfinite, d) && all(isfinite, slopes) &&
                          maximum(slopes) < ZERO
    end
    if direction_valid
        inform = 1
    else
        inform = _evalSD_face_refinement!(d, lambda, JF;
                                          deadline_ns=deadline_ns) ? 1 :
                 (deadline_reached() ? -2 : -1)
    end
    return d, lambda, inform
end
