"""
    select_ode_solver(solver_key::AbstractString)

Return the ODE solver for a key: `"auto"` (`AutoTsit5(Rosenbrock23())`, which switches between a non-stiff and a
stiff method), `"tsit5"` or `"rosenbrock23"`. Any other key throws an `ArgumentError`.
"""
function select_ode_solver(solver_key::AbstractString)
    if solver_key == "auto"
        return AutoTsit5(Rosenbrock23())
    elseif solver_key == "tsit5"
        return Tsit5()
    elseif solver_key == "rosenbrock23"
        return Rosenbrock23()
    else
        throw(ArgumentError(
            "Unknown ODE solver key '$(solver_key)'. Expected one of: \"auto\", \"tsit5\", \"rosenbrock23\"."
        ))
    end
end

# Integration errors near `newton_tol` can keep Newton's method from converging. Below 1e-13 rounding errors dominate,
# and above 1e-8 the finite-difference derivatives become inaccurate.
_return_map_tol(newton_tol) = clamp(newton_tol / 100, 1e-13, 1e-8)
_return_map_tol(newton_tol, given) = min(given, _return_map_tol(newton_tol))

_param_scale(p_min, p_max) = max(abs(p_min), abs(p_max))

# A step that suits a parameter near 1 is far too large for a capacitance in farads.
function _param_fd_step(fd_step, p_min, p_max)
    scale = _param_scale(p_min, p_max)
    return iszero(scale) ? fd_step : fd_step * scale
end

# BifurcationKit finds the first tangent from an orbit at `p + ds / η`, with `η = 150` by default. The limits keep
# this step above rounding errors and well inside `range`, the distance to the end of the interval.
function _first_step_divisor(ds, p_min, p_max, range=p_max - p_min)
    range > 0 || return 150.0
    scale = _param_scale(p_min, p_max)
    step = min(max(abs(ds) / 150, 1e-6 * scale), max(1e-3 * range, 1e-12 * scale))
    return abs(ds) / step
end
