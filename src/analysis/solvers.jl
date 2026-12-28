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
