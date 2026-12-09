const BB_SCALE_MIN = 1e-3
const BB_SCALE_MAX = 1e3
const BB_CURVATURE_TOL = 1e-6
const BB_GAMMA1 = 1e-2
const BB_GAMMA2 = 1e2

function bb_scales(x, next_x, J, next_J)
    displacement = next_x - x
    gradient_change = next_J - J
    length_s = norm(displacement)
    products = gradient_change * displacement
    scale = fill(BB_SCALE_MIN, size(J, 1))
    for i in eachindex(scale)
        value = products[i]
        if value > BB_CURVATURE_TOL
            scale[i] = clamp(value / length_s^2, BB_SCALE_MIN, BB_SCALE_MAX)
        elseif value < -BB_CURVATURE_TOL
            scale[i] = clamp(norm(view(gradient_change, i, :)) / length_s,
                             BB_SCALE_MIN, BB_SCALE_MAX)
        end
    end
    return scale
end

function use_bb_direction(theta, slope, d, sd)
    return theta < THETA_TOL && slope <= -BB_GAMMA1 * norm(sd)^2 &&
           norm(d) <= BB_GAMMA2 * norm(sd)
end
