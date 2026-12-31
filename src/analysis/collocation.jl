# Periodic orbits of autonomous flows as a boundary-value problem: orbit and period are continued together by
# orthogonal collocation. `continuation_branch` continues a fixed point of the Poincaré map.

# Returns a state on the section and the flow time of the next `period` Poincaré returns.
function _collocation_orbit_seed(sys::ContinuousODE, base_params::Vector{Float64}, period::Int;
                                 initial_point, solver, reltol::Float64, abstol::Float64,
                                 settle_time::Float64)
    autonomous = (du, u, p, t) -> (sys.f(du, u, p, 0.0); nothing)
    u_start = _resolve_initial_state(sys, initial_point)

    if settle_time > 0
        settle = solve(ODEProblem(autonomous, u_start, (0.0, settle_time), base_params),
                       solver; reltol=reltol, abstol=abstol, save_everystep=false, save_start=false)
        SciMLBase.successful_retcode(settle.retcode) || error(
            "Collocation seed: settling integration for $(sys.name) failed with retcode $(settle.retcode).")
        u_start = settle.u[end]
    end

    # Every wider window starts again from the settled state, so that all crossing times belong to one solution.
    direction = sys.section.direction
    g = u -> Float64(sys.section.condition(u, 0.0, nothing))
    window = max(4 * sys.tspan_hint, sys.tspan_hint) * (period + 2)
    for _ in 1:6
        sol = solve(ODEProblem(autonomous, u_start, (0.0, window), base_params),
                    solver; reltol=reltol, abstol=abstol)
        SciMLBase.successful_retcode(sol.retcode) || error(
            "Collocation seed: crossing integration for $(sys.name) failed with retcode $(sol.retcode).")
        grid = range(0.0, window; length=max(2000, 200 * (period + 2)))
        crossing_times = Float64[]
        prev = g(sol(first(grid)))
        for t in Iterators.drop(grid, 1)
            cur = g(sol(t))
            crossed = (direction >= 0 && prev < 0 && cur >= 0) ||
                      (direction <= 0 && prev > 0 && cur <= 0)
            crossed && push!(crossing_times, t)
            prev = cur
        end
        if length(crossing_times) >= period + 1
            u_orbit = collect(Float64, sol(crossing_times[1]))
            period_guess = crossing_times[period + 1] - crossing_times[1]
            return u_orbit, period_guess
        end
        window *= 2
    end
    error("Collocation seed: could not find $(period + 1) section crossing(s) for a period-$period orbit of $(sys.name); check the seed basin or increase settle_time.")
end

"""
    continuation_orbit_collocation(sys::ContinuousODE, config::CollocationConfig; kwargs...) -> OrbitBranchResult

Continue a periodic orbit of an autonomous flow in one parameter by orthogonal collocation, through
BifurcationKit.jl.

The orbit and its period are solved together as a boundary-value problem. This helps where the Poincaré map is
ill-conditioned, and it is an independent check of `continuation_branch`. The branch starts from the orbit on
which the trajectory from `initial_point` settles at `params`, so this orbit should be attracting. `period` is
the number of Poincaré returns per cycle.

A right-hand side that depends on time is evaluated at `t = 0` without a warning.

# References
- E. J. Doedel, H. B. Keller, J. P. Kernevez, "Numerical analysis and control of bifurcation problems (II):
  Bifurcation in infinite dimensions", Int. J. Bifurcation Chaos 1 (1991),
  <https://doi.org/10.1142/S0218127491000555>
"""
function continuation_orbit_collocation(sys::ContinuousODE, config::CollocationConfig;
                                        period::Int=1,
                                        params::Vector{Float64}=Float64[],
                                        initial_point::Union{Nothing, AbstractVector}=nothing,
                                        solver=Tsit5(),
                                        reltol::Float64=1e-9,
                                        abstol::Float64=1e-9)
    period >= 1 || throw(ArgumentError("continuation_orbit_collocation period must be >= 1, got $period."))
    cont = config.continuation
    base_params = _flow_start_params(sys, params, cont)
    p0 = base_params[cont.param_index]
    base_params = inject_param(base_params, cont.param_index, p0, cont.linked_param_indices)

    u_orbit, period_guess = _collocation_orbit_seed(
        sys, base_params, period;
        initial_point=initial_point, solver=solver, reltol=reltol, abstol=abstol,
        settle_time=config.settle_time)

    # The collocation solver evaluates the vector field very often, so Float64 parameters are written into one
    # buffer. Dual-typed parameters need a new vector.
    write_indices = unique(vcat(cont.param_index, cont.linked_param_indices))
    params_buffer = copy(base_params)
    inject = pt -> if pt isa Float64
        @inbounds for idx in write_indices
            params_buffer[idx] = pt
        end
        params_buffer
    else
        _codim2_inject_any(base_params, cont.param_index, pt, cont.linked_param_indices)
    end
    field! = (du, u, pt) -> (sys.f(du, u, inject(pt.p), 0.0); nothing)
    ode_rhs! = (du, u, pt, t) -> field!(du, u, pt)

    lens = (@optic _.p)
    bifprob = BifurcationProblem(field!, u_orbit, (p = p0,), lens; inplace=true,
                                 delta=_param_fd_step(sqrt(eps()), cont.p_min, cont.p_max))
    seed_sol = solve(ODEProblem(ode_rhs!, u_orbit, (0.0, period_guess * config.seed_span_factor), (p = p0,)),
                     solver; reltol=reltol, abstol=abstol)

    coll0 = Collocation(config.ntst, config.m; N=sys.dim,
                        jacobian=BifurcationKit.AutoDiffDense(), meshadapt=config.mesh_adapt)
    # BifurcationKit and PreallocationTools print harmless warnings about mesh adaptation and buffer sizes.
    # A failed solve still throws.
    coll, ci = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        generate_ci_problem(coll0, bifprob, seed_sol, period_guess; optimal_period=config.optimal_period)
    end

    opts = ContinuationPar(
        p_min=cont.p_min,
        p_max=cont.p_max,
        ds=cont.ds,
        dsmax=cont.dsmax,
        dsmin=cont.dsmin,
        max_steps=cont.max_steps,
        newton_options=NewtonPar(tol=cont.newton_tol, max_iterations=config.newton_max_iter),
        a=cont.a,
        η=_first_step_divisor(cont.ds, cont.p_min, cont.p_max),
        detect_bifurcation=0,  # collocation multipliers are unreliable, see `orbit_branch_multipliers`
        # All accessors read branch.sol, and BifurcationKit's docstring and struct disagree on the default.
        save_sol_every_step=1
    )
    branch = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        continuation(coll, ci, PALC(), opts; verbosity=0, bothside=config.bothside)
    end
    length(branch) > 0 || error(
        "Collocation continuation recorded no periodic-orbit points for the period-$period branch of $(sys.name) near parameter $p0.")

    return OrbitBranchResult(
        branch, coll, period,
        base_params, cont.param_index, collect(Int, cont.linked_param_indices),
        sys.name, sys.param_names[cont.param_index], :collocation, now()
    )
end

_orbit_branch_count(result::OrbitBranchResult) = length(result.branch.sol)

"""
    orbit_branch_parameters(result::OrbitBranchResult) -> Vector{Float64}

Parameter value of each stored orbit, in branch order.
"""
orbit_branch_parameters(result::OrbitBranchResult) = [Float64(s.p) for s in result.branch.sol]

"""
    orbit_branch_periods(result::OrbitBranchResult) -> Vector{Float64}

Flow period of each stored orbit, in the time unit of the equations.
"""
orbit_branch_periods(result::OrbitBranchResult) =
    # For a Collocation problem the period is part of the solution vector and the parameter argument is ignored.
    [Float64(getperiod(result.coll, s.x, nothing)) for s in result.branch.sol]

# BifurcationKit returns the states as a matrix or as a vector of state vectors.
_orbit_states_matrix(u::AbstractMatrix) = Matrix{Float64}(u)
_orbit_states_matrix(u::AbstractVector) = reduce(hcat, (collect(Float64, s) for s in u))

"""
    orbit_branch_orbit(result::OrbitBranchResult, i::Int) -> (t, states)

Times `t` over one period and the `dim × length(t)` matrix of states of the `i`-th stored orbit.
"""
function orbit_branch_orbit(result::OrbitBranchResult, i::Int)
    sol = get_periodic_orbit(result.coll, result.branch.sol[i].x, nothing)
    return collect(Float64, sol.t), _orbit_states_matrix(sol.u)
end

"""
    orbit_branch_amplitude(result::OrbitBranchResult; state_index=1) -> Vector{Float64}

Peak-to-peak value of one state coordinate over the mesh points of each stored orbit.
"""
function orbit_branch_amplitude(result::OrbitBranchResult; state_index::Int=1)
    amplitudes = Vector{Float64}(undef, _orbit_branch_count(result))
    for i in eachindex(result.branch.sol)
        _, states = orbit_branch_orbit(result, i)
        row = @view states[state_index, :]
        amplitudes[i] = maximum(row) - minimum(row)
    end
    return amplitudes
end

# Interpolated linearly between two samples, because the nearest sample alone does not lie on the section.
function _orbit_section_point(sys::ContinuousODE, t::AbstractVector, states::AbstractMatrix)
    direction = sys.section.direction
    g = j -> Float64(sys.section.condition(@view(states[:, j]), t[j], nothing))
    npts = size(states, 2)
    prev = g(1)
    for j in 2:npts
        cur = g(j)
        crossed = (direction >= 0 && prev < 0 && cur >= 0) ||
                  (direction <= 0 && prev > 0 && cur <= 0)
        if crossed
            denom = cur - prev
            s = denom == 0 ? 0.0 : clamp(-prev / denom, 0.0, 1.0)
            return collect(Float64, @view(states[:, j - 1]) .+ s .* (@view(states[:, j]) .- @view(states[:, j - 1])))
        end
        prev = cur
    end
    best_j, best_g = 1, abs(g(1))
    for j in 2:npts
        gj = abs(g(j))
        gj < best_g && ((best_j, best_g) = (j, gj))
    end
    @warn "Decoded collocation orbit has no section crossing in the configured direction; " *
          "using the nearest sample (|g| = $(best_g)). Return-map multipliers computed from " *
          "this point may be inaccurate." maxlog=3
    return collect(Float64, states[:, best_j])
end

"""
    orbit_branch_multipliers(result::OrbitBranchResult, sys::ContinuousODE, i::Int; kwargs...) -> Vector{ComplexF64}

Nontrivial Floquet multipliers of the `i`-th stored orbit: the eigenvalues of the Jacobian of the Poincaré
map at a section crossing of the orbit.

The keywords are those of `branch_stability`, but `ode_jacobian_method` defaults to `:variational`. The
multipliers of the collocation problem are not used, because spurious modes of the discretisation dominate them.
"""
function orbit_branch_multipliers(result::OrbitBranchResult, sys::ContinuousODE, i::Int;
                                  ode_jacobian_method::Symbol=:variational, kwargs...)
    t, states = orbit_branch_orbit(result, i)
    section_state = _orbit_section_point(sys, t, states)
    projected = _project_section_state(sys.section, section_state)
    pv = inject_param(result.base_params, result.param_index,
                       Float64(result.branch.sol[i].p), result.linked_param_indices)
    return _map_multipliers(sys, projected, pv, result.period;
                            ode_jacobian_method=ode_jacobian_method, kwargs...)
end

"""
    orbit_branch_stability(result::OrbitBranchResult, sys::ContinuousODE, i::Int; tol=1e-6, kwargs...)
        -> (stable, multipliers)

Multipliers of the `i`-th stored orbit from `orbit_branch_multipliers`, and whether all their moduli are at most
`1 + tol`.
"""
function orbit_branch_stability(result::OrbitBranchResult, sys::ContinuousODE, i::Int;
                                tol::Float64=1e-6, kwargs...)
    multipliers = orbit_branch_multipliers(result, sys, i; kwargs...)
    return _multipliers_are_stable(multipliers; tol=tol), multipliers
end
