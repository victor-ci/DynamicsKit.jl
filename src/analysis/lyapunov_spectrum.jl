function _lyapunov_spectrum_k(dim::Int, k::Int)
    kk = k <= 0 ? dim : k
    1 <= kk <= dim || throw(ArgumentError(
        "LyapunovSpectrumConfig.k=$k must satisfy 1 <= k <= state dimension $dim (0 selects the full dimension)."))
    return kk
end

function _lyapunov_spectrum_failure(k::Int, status::Symbol, kind::Symbol,
                                    params::AbstractVector, system_name::String)
    return LyapunovSpectrumResult(
        fill(NaN, k),
        Matrix{Float64}(undef, 0, k),
        status,
        0,
        0.0,
        kind,
        collect(Float64, params),
        system_name,
        now()
    )
end

# Builds only the first `k` columns of Q. The column signs make the diagonal of R positive, which keeps the frame
# continuous from one interval to the next.
function _lyapunov_qr_step(Y::AbstractMatrix, k::Int)
    dim = size(Y, 1)
    factorization = qr(Y)
    frame = Matrix{Float64}(I, dim, k)
    lmul!(factorization.Q, frame)
    R = factorization.R
    log_stretch = Vector{Float64}(undef, k)
    ok = true
    for i in 1:k
        rii = R[i, i]
        magnitude = abs(rii)
        if rii < 0
            @views frame[:, i] .*= -1.0
        end
        if magnitude > 0 && isfinite(magnitude)
            log_stretch[i] = log(magnitude)
        else
            log_stretch[i] = -Inf
            ok = false
        end
    end
    return frame, log_stretch, ok
end

"""
    lyapunov_spectrum(sys, config::LyapunovSpectrumConfig; params=Float64[], initial_point=nothing, kwargs...)
        -> LyapunovSpectrumResult

Estimate all Lyapunov exponents, or the `config.k` largest, at one operating point.

Orthonormal tangent vectors are propagated with the Jacobian of the map or the variational equation of the flow and
orthonormalised again by QR. The exponents are the averaged logarithms of the stretching factors, per iteration for
a map and per unit of time for a flow. A bounded flow that does not approach an equilibrium has one exponent near
zero, which is a check of the result.

The equations must accept dual numbers. Empty `params` mean zeros for a map and `sys.default_params` for a flow. If
`estimation_status` is not `:ok`, all exponents are `NaN`; `:collapsed` means that a tangent vector shrank to zero.

# References
- G. Benettin, L. Galgani, A. Giorgilli, J.-M. Strelcyn, "Lyapunov Characteristic Exponents for smooth dynamical
  systems and for hamiltonian systems; A method for computing all of them. Part 2: Numerical application",
  Meccanica 15 (1980), <https://doi.org/10.1007/BF02128237>
"""
function lyapunov_spectrum(sys::DiscreteMap, config::LyapunovSpectrumConfig;
                           params::AbstractVector=Float64[],
                           initial_point::Union{Nothing, AbstractVector}=nothing)
    dim = sys.dim
    k = _lyapunov_spectrum_k(dim, config.k)
    pv = isempty(params) ? zeros(Float64, length(sys.param_names)) : collect(Float64, params)
    point = isnothing(initial_point) ? zeros(SVector{dim, Float64}) : SVector{dim, Float64}(initial_point)

    map_rule = x -> sys.f(SVector{dim}(x), pv)
    frame = Matrix{Float64}(I, dim, dim)[:, 1:k]
    log_sum = zeros(Float64, k)
    convergence = Matrix{Float64}(undef, config.steps, k)
    accumulated = 0

    state_buffer = Vector{Float64}(undef, dim)
    jacobian = Matrix{Float64}(undef, dim, dim)
    evolved = Matrix{Float64}(undef, dim, k)
    jac_config = ForwardDiff.JacobianConfig(map_rule, state_buffer)

    total_intervals = config.transient + config.steps
    for interval in 1:total_intervals
        status = _map_state_status(point, config.divergence_cutoff)
        status == :ok || return _lyapunov_spectrum_failure(k, status, :discrete_map, pv, sys.name)

        copyto!(state_buffer, point)
        ForwardDiff.jacobian!(jacobian, map_rule, state_buffer, jac_config)
        mul!(evolved, jacobian, frame)
        frame, log_stretch, ok = _lyapunov_qr_step(evolved, k)
        ok || return _lyapunov_spectrum_failure(k, :collapsed, :discrete_map, pv, sys.name)

        if interval > config.transient
            accumulated += 1
            @. log_sum += log_stretch
            @views convergence[accumulated, :] .= log_sum ./ accumulated
        end

        point = sys.f(point, pv)
    end

    exponents = log_sum ./ config.steps
    order = sortperm(exponents; rev=true)
    return LyapunovSpectrumResult(
        exponents[order],
        convergence[:, order],
        :ok,
        config.steps,
        Float64(config.steps),
        :discrete_map,
        pv,
        sys.name,
        now()
    )
end

function lyapunov_spectrum(sys::ContinuousODE, config::LyapunovSpectrumConfig;
                           params::AbstractVector=Float64[],
                           initial_point::Union{Nothing, AbstractVector}=nothing,
                           solver=Tsit5(),
                           reltol::Float64=1e-9,
                           abstol::Float64=1e-9)
    dim = sys.dim
    k = _lyapunov_spectrum_k(dim, config.k)
    pv = _resolve_continuous_params(sys, collect(Float64, params))
    u0 = _resolve_initial_state(sys, initial_point)
    _map_state_status(u0, config.divergence_cutoff) == :ok || return _lyapunov_spectrum_failure(
        k, :invalid_state, :continuous_flow, pv, sys.name)

    rhs! = _flow_variational_rhs(sys, dim, k, pv)
    frame = Matrix{Float64}(I, dim, dim)[:, 1:k]
    z = Vector{Float64}(undef, dim + dim * k)
    copyto!(z, 1, collect(Float64, u0), 1, dim)
    copyto!(z, dim + 1, vec(frame), 1, dim * k)
    log_sum = zeros(Float64, k)
    convergence = Matrix{Float64}(undef, config.steps, k)
    accumulated = 0
    accumulated_time = 0.0

    problem = ODEProblem(rhs!, z, (0.0, config.renorm_dt), pv)
    integrator = init(problem, solver; reltol=reltol, abstol=abstol,
                      save_everystep=false, save_start=false, save_end=false)

    total_intervals = config.transient + config.steps
    for interval in 1:total_intervals
        solve!(integrator)
        SciMLBase.successful_retcode(integrator.sol.retcode) || return _lyapunov_spectrum_failure(
            k, :integration_failed, :continuous_flow, pv, sys.name)

        state = @view integrator.u[1:dim]
        status = _map_state_status(state, config.divergence_cutoff)
        status == :ok || return _lyapunov_spectrum_failure(k, status, :continuous_flow, pv, sys.name)

        evolved = reshape(integrator.u[(dim + 1):(dim + dim * k)], dim, k)
        frame, log_stretch, ok = _lyapunov_qr_step(evolved, k)
        ok || return _lyapunov_spectrum_failure(k, :collapsed, :continuous_flow, pv, sys.name)

        if interval > config.transient
            accumulated += 1
            accumulated_time += config.renorm_dt
            @. log_sum += log_stretch
            @views convergence[accumulated, :] .= log_sum ./ accumulated_time
        end

        if interval < total_intervals
            copyto!(z, 1, integrator.u, 1, dim)
            copyto!(z, dim + 1, vec(frame), 1, dim * k)
            # Time continues across the windows, for right-hand sides that depend on `t`.
            window_start = interval * config.renorm_dt
            reinit!(integrator, z; t0=window_start, tf=window_start + config.renorm_dt)
        end
    end

    exponents = log_sum ./ accumulated_time
    order = sortperm(exponents; rev=true)
    return LyapunovSpectrumResult(
        exponents[order],
        convergence[:, order],
        :ok,
        config.steps,
        accumulated_time,
        :continuous_flow,
        pv,
        sys.name,
        now()
    )
end
