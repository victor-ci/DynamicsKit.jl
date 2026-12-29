# Pseudo-arclength continuation of connecting orbits. The first point is corrected with the secondary parameter
# fixed at its seed value; from there both parameters are free.

# --- unknown-vector slot indices ---

_slot_T(prob::_ConnectingProblem) = _state_count(prob) + prob.n * (_has_target(prob) ? 2 : 1) + 1
_slot_primary(prob::_ConnectingProblem) = _slot_T(prob) + 1
_slot_secondary(prob::_ConnectingProblem) = _slot_T(prob) + 2
_valid_return_time(T::Real, max_return_time::Real=Inf) =
    isfinite(T) && T > 0 && T <= max_return_time

# --- seed construction ---

function _resample_states(t::AbstractVector, states::AbstractMatrix, M::Int)
    n = size(states, 1)
    tmin, tmax = first(t), last(t)
    span = tmax - tmin
    out = Matrix{Float64}(undef, n, M + 1)
    if span <= 0
        for j in 1:M + 1
            out[:, j] = states[:, 1]
        end
        return out
    end
    for j in 1:M + 1
        τ = tmin + span * (j - 1) / M
        idx = searchsortedlast(t, τ)
        idx = clamp(idx, 1, length(t) - 1)
        t0, t1 = t[idx], t[idx + 1]
        w = t1 > t0 ? (τ - t0) / (t1 - t0) : 0.0
        out[:, j] = (1 - w) .* states[:, idx] .+ w .* states[:, idx + 1]
    end
    return out
end

# Cuts a closed orbit with the sample times `t` open at sample `slowest`. At both ends the part closer to that sample
# than 1 % of the orbit size is left out. Close to the equilibrium the ends do not lie along its unstable and stable
# directions, and the conditions on their distance become singular. Returns `M + 1` states at equal time steps and the
# duration.
function _open_cycle(t::AbstractVector, cycle::AbstractMatrix, slowest::Int, M::Int)
    period = t[end] - t[1]
    times = vcat(t[slowest:end-1], t[1:slowest] .+ period)
    states = _rotate_closed_cycle(cycle, slowest)
    distances = [norm(states[:, j] - states[:, 1]) for j in axes(states, 2)]
    outside = findall(>(0.01 * maximum(distances)), distances)
    kept = first(outside):last(outside)
    return _resample_states(times[kept], states[:, kept], M), times[last(kept)] - times[first(kept)]
end

# --- per-point diagnostics ---

# Orthonormal complement of `flow` within the span of `basis`, oriented so that (flow, complement) has the
# orientation of `basis`.
function _flow_complement(basis::AbstractMatrix, flow::AbstractVector)
    k = size(basis, 2)
    k == 1 && return zeros(size(basis, 1), 0)
    c = basis' * flow
    K = (qr(reshape(c, k, 1)).Q * Matrix{Float64}(I, k, k))[:, 2:k]
    det(hcat(c, K)) < 0 && (K[:, 1] .*= -1)
    return basis * K
end

# Carries `normal`, a basis of directions normal to the flow, along the orbit with V̇ = A(t) V, with `backward` from
# the last mesh point to the first. The matrix exponential keeps the orientation for every step length; the
# trapezoidal rule reverses it where a direction contracts strongly within one mesh interval. The flow direction is
# removed in every step, because it is known at every point and transporting it would only add a growing error.
function _transport_normal(prob::_ConnectingProblem, U::AbstractMatrix, T::Real, p::AbstractVector,
                           normal::AbstractMatrix; backward::Bool=false)
    h = (backward ? -T : T) / (2 * prob.M)
    order = backward ? (prob.M + 1:-1:1) : (1:prob.M + 1)
    V = Matrix{Float64}(normal)
    A_i = _field_jacobian(prob.field, Vector{Float64}(U[:, first(order)]), p)
    for j in order[2:end]
        u = Vector{Float64}(U[:, j])
        A_next = _field_jacobian(prob.field, u, p)
        V = exp(h .* (A_i .+ A_next)) * V
        flow = normalize(prob.field(u, p))
        F = qr(V - flow * (flow' * V))
        V = Matrix(F.Q) .* sign.(diag(F.R))'
        A_i = A_next
    end
    return V
end

# The tangent space of the stable manifold at the start of the orbit and the unstable eigenspace share the flow
# direction. At an inclination flip the two together contain the leading stable direction. With `backward=false`
# the same is done for reversed time.
function _inclination_test(prob::_ConnectingProblem, U::AbstractMatrix, T::Real, p::AbstractVector,
                           own::_SaddleSide, other::_SaddleSide; backward::Bool)
    flow(j) = normalize(prob.field(Vector{Float64}(U[:, j]), p))
    from, to = backward ? (size(U, 2), 1) : (1, size(U, 2))
    normal = _transport_normal(prob, U, T, p, _flow_complement(own.basis, flow(from)); backward=backward)
    return det(hcat(flow(to), normal, _flow_complement(other.basis, flow(to)), own.leading.right))
end

# The functions are listed at `homoclinic_special_point_label`. A side with one eigenvalue gives NaN with
# `:unavailable`; for `:degenerate` see `_LeadingDirection`.
function _flip_tests(prob::_ConnectingProblem, U::AbstractMatrix, xs::AbstractVector,
                     T::Real, p::AbstractVector, frame::_SaddleFrame;
                     test_orbit_flip::Bool, test_inclination_flip::Bool)
    out = Dict{Symbol, Tuple{Float64, Symbol}}()
    # The orbit returns along the stable side and leaves along the unstable one.
    sides = ((:ofs, :ifs, frame.stable, frame.unstable, true), (:ofu, :ifu, frame.unstable, frame.stable, false))
    for (orbit_code, inclination_code, own, other, backward) in sides
        (; left, status) = own.leading
        value(v) = (abs(v) <= 1e-10 ? 0.0 : v, status)    # rounding errors must not change the sign
        single = size(own.basis, 2) < 2
        if test_orbit_flip
            d = U[:, backward ? size(U, 2) : 1] .- xs
            out[orbit_code] = single ? (NaN, :unavailable) : value(norm(d) > 0 ? dot(left, d) / norm(d) : 0.0)
        end
        if test_inclination_flip
            out[inclination_code] = single ? (NaN, :unavailable) :
                value(_inclination_test(prob, U, T, p, own, other; backward=backward))
        end
    end
    return out
end

struct _LocusPoint
    z::Vector{Float64}
    primary::Float64
    secondary::Float64
    T::Float64
    xs::Vector{Float64}
    xt::Vector{Float64}
    eps_start::Float64
    eps_end::Float64
    residual::Float64
    path::Symbol
    tests::Dict{Symbol, Float64}
    statuses::Dict{Symbol, Symbol}
    U::Matrix{Float64}
end

struct _CycleConnectionPoint
    z::Vector{Float64}
    primary::Float64
    secondary::Float64
    T::Float64
    source_period::Float64
    target_period::Float64
    source_phase_point::Vector{Float64}
    target_phase_point::Vector{Float64}
    eps_start::Float64
    eps_end::Float64
    residual::Float64
    path::Symbol
    U::Matrix{Float64}
end

function _describe_point(prob::_ConnectingProblem, corr::_CorrectorResult, cfg::ConnectingOrbitConfig)
    z = corr.z
    U, xs, xt, T, α, β = _unpack(z, prob)
    Umat = Matrix{Float64}(U)
    xsv = collect(Float64, xs)
    xtv = collect(Float64, xt)
    p = _param_vector(prob, Float64(α), Float64(β), Float64)
    eps_start = norm(Umat[:, 1] .- xsv)
    eps_end = norm(Umat[:, end] .- xtv)

    tests = Dict{Symbol, Float64}()
    statuses = Dict{Symbol, Symbol}()
    if cfg.detect_events
        A_src = _field_jacobian(prob.field, xsv, p)
        for (k, (v, s)) in _eigen_test_functions(A_src)
            tests[k] = v
            statuses[k] = s
        end
    end
    return _LocusPoint(collect(Float64, z), Float64(α), Float64(β), Float64(T),
                       xsv, xtv, eps_start, eps_end, corr.residual, corr.path,
                       tests, statuses, Umat)
end

# Needs the points in curve order, because every frame takes its signs from the previous one.
function _add_flip_tests!(ordered::Vector{_LocusPoint}, prob::_ConnectingProblem, cfg::ConnectingOrbitConfig)
    (cfg.detect_events && prob.kind == :homoclinic && (cfg.test_orbit_flip || cfg.test_inclination_flip)) ||
        return ordered
    frame = nothing
    for pt in ordered
        p = _param_vector(prob, pt.primary, pt.secondary, Float64)
        frame = _saddle_frame(_field_jacobian(prob.field, pt.xs, p), frame)
        for (code, (value, status)) in _flip_tests(prob, pt.U, pt.xs, pt.T, p, frame;
                                                   test_orbit_flip=cfg.test_orbit_flip,
                                                   test_inclination_flip=cfg.test_inclination_flip)
            pt.tests[code] = value
            pt.statuses[code] = status
        end
    end
    return ordered
end

function _describe_cycle_connection_point(prob::_CycleConnectionProblem,
                                          corr::_CorrectorResult)
    z = corr.z
    U, source_cycle, target_cycle, Tconn, Tsource, Ttarget, α, β =
        _unpack_cycle_connection(z, prob)
    Umat = Matrix{Float64}(U)
    src = collect(Float64, view(source_cycle, :, 1))
    tgt = collect(Float64, view(target_cycle, :, 1))
    eps_start = norm(Umat[:, 1] .- src)
    eps_end = norm(Umat[:, end] .- tgt)
    return _CycleConnectionPoint(
        collect(Float64, z), Float64(α), Float64(β), Float64(Tconn),
        Float64(Tsource), Float64(Ttarget), src, tgt, eps_start, eps_end,
        corr.residual, corr.path, Umat)
end

# --- continuation sweeps ---

function _sweep!(points::Vector{_LocusPoint}, prob::_ConnectingProblem,
                 z1::Vector{Float64}, cfg::ConnectingOrbitConfig, ds_sign::Int;
                 max_return_time::Float64=Inf, projector_refresh::Int=1)
    cont = cfg.continuation
    βslot = _slot_secondary(prob)
    tslot = _slot_T(prob)
    tol = cont.newton_tol
    maxiter = cont.newton_max_iter
    β1 = z1[βslot]
    ds0 = ds_sign * abs(cont.ds)

    z_pred = copy(z1)
    z_pred[βslot] += ds0
    target = β1 + ds0
    boot = _gauss_newton(prob, z_pred; extra=z -> [z[βslot] - target], tol=tol,
                         maxiter=maxiter, use_fallback=cfg.use_fallback,
                         fallback_max_iter=cfg.fallback_max_iter,
                         projector_refresh=projector_refresh)
    boot.converged || return
    # `max_return_time` is a limit, so a longer orbit ends this direction and is not stored.
    !_valid_return_time(boot.z[tslot], max_return_time) && return
    push!(points, _describe_point(prob, boot, cfg))

    τ = boot.z .- z1
    nτ = norm(τ)
    nτ > 0 || return
    τ ./= nτ
    z_prev = boot.z
    ds = abs(ds0)    # τ already points away from the start
    failures = 0
    for _ in 1:cont.max_steps
        z_pred = z_prev .+ ds .* τ
        r = _gauss_newton(prob, z_pred; extra=z -> [dot(z .- z_prev, τ) - ds], tol=tol,
                          maxiter=maxiter, use_fallback=cfg.use_fallback,
                          fallback_max_iter=cfg.fallback_max_iter,
                          projector_refresh=projector_refresh)
        if !r.converged
            ds /= 2
            failures += 1
            (ds < cont.dsmin || failures > 40) && break
            continue
        end
        !_valid_return_time(r.z[tslot], max_return_time) && break
        failures = 0
        τnew = r.z .- z_prev
        nn = norm(τnew)
        nn > 0 || break
        τnew ./= nn
        dot(τnew, τ) < 0 && (τnew .*= -1)
        τ = τnew
        z_prev = r.z
        push!(points, _describe_point(prob, r, cfg))
        β = z_prev[βslot]
        (β < cont.p_min || β > cont.p_max) && break
        ds = min(1.1ds, cont.dsmax)
    end
    return
end

function _valid_cycle_connection_times(prob::_CycleConnectionProblem, z::AbstractVector,
                                       max_return_time::Real)
    Tconn = z[_cycle_connection_slot_T(prob)]
    Tsource = z[_cycle_connection_slot_source_period(prob)]
    Ttarget = z[_cycle_connection_slot_target_period(prob)]
    return _valid_return_time(Tconn, max_return_time) &&
           isfinite(Tsource) && Tsource > 0 &&
           isfinite(Ttarget) && Ttarget > 0
end

function _cycle_connection_sweep!(points::Vector{_CycleConnectionPoint},
                                  prob::_CycleConnectionProblem,
                                  z1::Vector{Float64}, cfg::ConnectingOrbitConfig,
                                  ds_sign::Int; max_return_time::Float64=Inf,
                                  projector_refresh::Int=1)
    cont = cfg.continuation
    βslot = _cycle_connection_slot_secondary(prob)
    tol = cont.newton_tol
    maxiter = cont.newton_max_iter
    β1 = z1[βslot]
    ds0 = ds_sign * abs(cont.ds)

    z_pred = copy(z1)
    z_pred[βslot] += ds0
    target = β1 + ds0
    boot = _correct_cycle_connection(prob, z_pred; extra=z -> [z[βslot] - target],
                                     tol=tol, maxiter=maxiter,
                                     use_fallback=cfg.use_fallback,
                                     fallback_max_iter=cfg.fallback_max_iter,
                                     projector_refresh=projector_refresh)
    boot.converged || return
    _valid_cycle_connection_times(prob, boot.z, max_return_time) || return

    # The tangent comes from the Jacobian. A secant is unreliable here, because the errors of the orbit duration and of
    # the cycle phases can exceed the step.
    τ = _cycle_connection_tangent(prob, boot.z)
    isnothing(τ) && return
    push!(points, _describe_cycle_connection_point(prob, boot))
    τ[βslot] * ds_sign < 0 && (τ .*= -1)
    z_prev = boot.z
    ds = abs(ds0)
    failures = 0
    for _ in 1:cont.max_steps
        z_pred = z_prev .+ ds .* τ
        r = _correct_cycle_connection(prob, z_pred;
                                      extra=z -> [dot(z .- z_prev, τ) - ds],
                                      tol=tol, maxiter=maxiter,
                                      use_fallback=cfg.use_fallback,
                                      fallback_max_iter=cfg.fallback_max_iter,
                                      projector_refresh=projector_refresh)
        if !r.converged
            ds /= 2
            failures += 1
            (ds < cont.dsmin || failures > 40) && break
            continue
        end
        _valid_cycle_connection_times(prob, r.z, max_return_time) || break
        failures = 0
        τnew = _cycle_connection_tangent(prob, r.z)
        isnothing(τnew) && break
        dot(τnew, τ) < 0 && (τnew .*= -1)
        τ = τnew
        z_prev = r.z
        push!(points, _describe_cycle_connection_point(prob, r))
        β = z_prev[βslot]
        (β < cont.p_min || β > cont.p_max) && break
        ds = min(1.1ds, cont.dsmax)
    end
    return
end

# --- special-point detection ---

# `:sh` repeats `:nsf` or `:nff`. `:bt` and `:nch` vanish where the equilibrium is no longer hyperbolic, which the
# curve cannot pass.
const _HOMOCLINIC_VALUES_WITHOUT_EVENT = (:sh, :bt, :nch)

function _detect_special_points(ordered::Vector{_LocusPoint})
    specials = HomoclinicSpecialPoint[]
    isempty(ordered) && return specials
    codes = Symbol[]
    for pt in ordered
        for k in keys(pt.tests)
            k in codes || k in _HOMOCLINIC_VALUES_WITHOUT_EVENT || push!(codes, k)
        end
    end
    usable(pt, code) = haskey(pt.tests, code) && isfinite(pt.tests[code]) &&
                       get(pt.statuses, code, :available) == :available
    for code in codes
        values = [usable(pt, code) ? pt.tests[code] : NaN for pt in ordered]
        for (i, a) in pairs(ordered)
            va = values[i]
            if iszero(va)
                # A zero counts only between values of opposite sign, because a function can also vanish on a part of
                # the curve.
                next = findnext(!iszero, values, i)
                i > 1 && next !== nothing && values[i - 1] * values[next] < 0 || continue
                push!(specials, HomoclinicSpecialPoint(code, homoclinic_special_point_label(code),
                                                       i, a.primary, a.secondary, va, :available, 1.0))
                continue
            end
            i < length(ordered) && va * values[i + 1] < 0 || continue
            b, vb = ordered[i + 1], values[i + 1]
            w = va / (va - vb)
            pprimary = a.primary + w * (b.primary - a.primary)
            psecondary = a.secondary + w * (b.secondary - a.secondary)
            denom = abs(va) + abs(vb) + eps()
            quality = clamp(1.0 - abs(va + vb) / denom, 0.0, 1.0)
            push!(specials, HomoclinicSpecialPoint(code, homoclinic_special_point_label(code),
                                                   i, pprimary, psecondary, 0.0, :available, quality))
        end
    end
    return specials
end

# --- orbit retention ---

function _retain_orbits(ordered::Vector{_LocusPoint}, cfg::ConnectingOrbitConfig)
    records = HomoclinicOrbitRecord[]
    isempty(ordered) && return records
    stride = max(cfg.orbit_save_stride, 1)
    indices = collect(1:stride:length(ordered))
    length(indices) > cfg.max_saved_orbits &&
        (indices = indices[round.(Int, range(1, length(indices), length=cfg.max_saved_orbits))])
    for (rank, idx) in enumerate(indices)
        pt = ordered[idx]
        M = size(pt.U, 2) - 1
        t = collect(range(0.0, pt.T, length=M + 1))
        push!(records, HomoclinicOrbitRecord(idx, t, copy(pt.U), copy(pt.xs),
                                             pt.primary, pt.secondary, pt.T,
                                             pt.eps_start, pt.eps_end))
    end
    return records
end

function _retain_cycle_connection_orbits(ordered::Vector{_CycleConnectionPoint},
                                         cfg::ConnectingOrbitConfig)
    records = HomoclinicOrbitRecord[]
    isempty(ordered) && return records
    stride = max(cfg.orbit_save_stride, 1)
    indices = collect(1:stride:length(ordered))
    length(indices) > cfg.max_saved_orbits &&
        (indices = indices[round.(Int, range(1, length(indices), length=cfg.max_saved_orbits))])
    for idx in indices
        pt = ordered[idx]
        M = size(pt.U, 2) - 1
        t = collect(range(0.0, pt.T, length=M + 1))
        push!(records, HomoclinicOrbitRecord(
            idx, t, copy(pt.U), copy(pt.source_phase_point),
            pt.primary, pt.secondary, pt.T, pt.eps_start, pt.eps_end))
    end
    return records
end

# --- top-level continuation ---

function _run_connecting_orbit_continuation(
        sys::ContinuousODE, prob::_ConnectingProblem,
        seed::_ConnectingSeed, cfg::ConnectingOrbitConfig;
        source_period::Int=0, source_index::Int=0, provenance::String="")
    max_return_time = cfg.max_return_time
    projector_refresh = cfg.projector_refresh

    if !_valid_return_time(seed.T, max_return_time)
        throw(ArgumentError(
            "Seed truncation_time must be finite, positive, and no greater than " *
            "max_return_time $(max_return_time); received $(seed.T)."))
    end

    z_seed = _seed_vector(prob, seed)
    bc0 = _refresh_bc(prob, z_seed)
    k = _validate_geometry(prob, bc0)

    cont = cfg.continuation
    bslot = _slot_secondary(prob)
    tslot = _slot_T(prob)
    first_corr = _gauss_newton(prob, z_seed; extra=z -> [z[bslot] - seed.secondary],
                               tol=cont.newton_tol, maxiter=cont.newton_max_iter,
                               use_fallback=cfg.use_fallback,
                               fallback_max_iter=cfg.fallback_max_iter,
                               projector_refresh=projector_refresh)
    if !first_corr.converged
        throw(ErrorException(
            "Connecting-orbit corrector failed to converge on the seed point " *
            "(final residual = $(first_corr.residual)). Improve the seed orbit/saddle " *
            "guess, refine the mesh (n_mesh), or adjust epsilon_start/epsilon_end."))
    end

    T_first = first_corr.z[tslot]
    _valid_return_time(T_first) ||
        throw(ErrorException(
            "Connecting-orbit corrector converged, but the corrected truncation " *
            "time T = $(T_first) is not finite and positive. Check the seed orbit and " *
            "mesh configuration."))
    if isfinite(max_return_time) && T_first > max_return_time
        throw(ErrorException(
            "Connecting-orbit corrector converged, but the corrected truncation " *
            "time T = $(T_first) exceeds max_return_time $(max_return_time). The initial " *
            "seed point cannot be accepted. Reduce truncation_time or increase " *
            "max_return_time."))
    end

    first_point = _describe_point(prob, first_corr, cfg)

    forward = _LocusPoint[]
    _sweep!(forward, prob, first_corr.z, cfg, 1;
            max_return_time=max_return_time, projector_refresh=projector_refresh)
    backward = _LocusPoint[]
    if cfg.bothside
        _sweep!(backward, prob, first_corr.z, cfg, -1;
                max_return_time=max_return_time, projector_refresh=projector_refresh)
    end

    ordered = _add_flip_tests!(vcat(reverse(backward), [first_point], forward), prob, cfg)

    npts = length(ordered)
    n = prob.n
    primary_values = [pt.primary for pt in ordered]
    secondary_values = [pt.secondary for pt in ordered]
    return_times = [pt.T for pt in ordered]
    epsilon_start_values = [pt.eps_start for pt in ordered]
    epsilon_end_values = [pt.eps_end for pt in ordered]
    residuals = [pt.residual for pt in ordered]
    corrector_paths = [pt.path for pt in ordered]
    saddles = Matrix{Float64}(undef, n, npts)
    target_saddles = Matrix{Float64}(undef, n, npts)
    for (j, pt) in enumerate(ordered)
        saddles[:, j] = pt.xs
        target_saddles[:, j] = pt.xt
    end

    codes = Symbol[]
    for pt in ordered, kcode in keys(pt.tests)
        kcode in codes || push!(codes, kcode)
    end
    test_functions = Dict{Symbol, Vector{Float64}}()
    test_statuses = Dict{Symbol, Vector{Symbol}}()
    for code in codes
        test_functions[code] = [get(pt.tests, code, NaN) for pt in ordered]
        test_statuses[code] = [get(pt.statuses, code, :available) for pt in ordered]
    end

    specials = _detect_special_points(ordered)
    orbits = _retain_orbits(ordered, cfg)

    fallback_points = count(==(:fallback), corrector_paths)
    diagnostics = Dict{String, Any}(
        "kind" => String(prob.kind),
        "mesh_intervals" => prob.M,
        "epsilon_start" => prob.eps0,
        "epsilon_end" => prob.eps1,
        "deficiency" => k,
        "n_points" => npts,
        "fallback_points" => fallback_points,
        "max_residual" => isempty(residuals) ? 0.0 : maximum(residuals),
        "source_stable_dim" => bc0.ns_src,
        "target_unstable_dim" => bc0.nu_tgt,
        "seed_source" => provenance,
    )

    primary_index = prob.primary_index
    secondary_index = prob.secondary_index
    pnames = _param_name_tuple(sys, primary_index, secondary_index)

    return HomoclinicBranchResult(
        primary_values, secondary_values, return_times,
        epsilon_start_values, epsilon_end_values,
        saddles, target_saddles, test_functions, test_statuses, specials, orbits,
        residuals, corrector_paths, prob.kind,
        source_period, source_index, seed.primary,
        copy(prob.base_params), primary_index, secondary_index,
        sys.name, pnames, diagnostics, now())
end

function _run_cycle_connection_continuation(
        sys::ContinuousODE, prob::_CycleConnectionProblem,
        seed_z::Vector{Float64}, cfg::ConnectingOrbitConfig;
        provenance::String="")
    max_return_time = cfg.max_return_time
    projector_refresh = cfg.projector_refresh
    if !_valid_cycle_connection_times(prob, seed_z, max_return_time)
        throw(ArgumentError(
            "Seed cycle-connection times must be finite and positive, and the " *
            "connecting truncation_time must not exceed max_return_time."))
    end

    bc0 = _refresh_cycle_connection_bc(prob, seed_z)
    k = _validate_cycle_connection_geometry(prob, bc0)
    cont = cfg.continuation
    bslot = _cycle_connection_slot_secondary(prob)
    first_corr = _correct_cycle_connection(
        prob, seed_z; extra=z -> [z[bslot] - seed_z[bslot]],
        tol=cont.newton_tol, maxiter=cont.newton_max_iter,
        use_fallback=cfg.use_fallback,
        fallback_max_iter=cfg.fallback_max_iter,
        projector_refresh=projector_refresh)
    if !first_corr.converged
        throw(ErrorException(
            "Cycle-connection corrector failed to converge on the seed point " *
            "(final residual = $(first_corr.residual)). Improve the cycle/orbit " *
            "guess, refine the mesh, or adjust epsilon_start/epsilon_end."))
    end
    _valid_cycle_connection_times(prob, first_corr.z, max_return_time) ||
        throw(ErrorException(
            "Cycle-connection corrector converged, but one corrected period is " *
            "non-positive/non-finite or the connecting time exceeds max_return_time."))

    first_point = _describe_cycle_connection_point(prob, first_corr)
    forward = _CycleConnectionPoint[]
    _cycle_connection_sweep!(forward, prob, first_corr.z, cfg, 1;
                             max_return_time=max_return_time,
                             projector_refresh=projector_refresh)
    backward = _CycleConnectionPoint[]
    if cfg.bothside
        _cycle_connection_sweep!(backward, prob, first_corr.z, cfg, -1;
                                 max_return_time=max_return_time,
                                 projector_refresh=projector_refresh)
    end
    ordered = vcat(reverse(backward), [first_point], forward)

    npts = length(ordered)
    n = prob.n
    primary_values = [pt.primary for pt in ordered]
    secondary_values = [pt.secondary for pt in ordered]
    return_times = [pt.T for pt in ordered]
    epsilon_start_values = [pt.eps_start for pt in ordered]
    epsilon_end_values = [pt.eps_end for pt in ordered]
    residuals = [pt.residual for pt in ordered]
    corrector_paths = [pt.path for pt in ordered]
    source_phase_points = Matrix{Float64}(undef, n, npts)
    target_phase_points = Matrix{Float64}(undef, n, npts)
    for (j, pt) in enumerate(ordered)
        source_phase_points[:, j] = pt.source_phase_point
        target_phase_points[:, j] = pt.target_phase_point
    end
    orbits = _retain_cycle_connection_orbits(ordered, cfg)
    fallback_points = count(==(:fallback), corrector_paths)
    first_bc = _refresh_cycle_connection_bc(prob, first_corr.z)
    diagnostics = Dict{String, Any}(
        "kind" => "cycle_connection",
        "mesh_intervals" => prob.M,
        "source_cycle_intervals" => prob.Ls,
        "target_cycle_intervals" => prob.Lt,
        "epsilon_start" => prob.eps0,
        "epsilon_end" => prob.eps1,
        "deficiency" => k,
        "n_points" => npts,
        "fallback_points" => fallback_points,
        "max_residual" => isempty(residuals) ? 0.0 : maximum(residuals),
        "source_stable_floquet_dim" => first_bc.source_split.ns,
        "source_unstable_floquet_dim" => first_bc.source_split.nu,
        "target_stable_floquet_dim" => first_bc.target_split.ns,
        "target_unstable_floquet_dim" => first_bc.target_split.nu,
        "source_cycle_period" => first_point.source_period,
        "target_cycle_period" => first_point.target_period,
        "seed_source" => provenance,
        "phase" => "free source/target cycle phase with an integral connection phase condition",
    )
    pnames = _param_name_tuple(sys, prob.primary_index, prob.secondary_index)
    return HomoclinicBranchResult(
        primary_values, secondary_values, return_times,
        epsilon_start_values, epsilon_end_values,
        source_phase_points, target_phase_points,
        Dict{Symbol, Vector{Float64}}(), Dict{Symbol, Vector{Symbol}}(),
        HomoclinicSpecialPoint[], orbits,
        residuals, corrector_paths, :cycle_connection,
        0, 0, first_point.primary,
        copy(prob.base_params), prob.primary_index, prob.secondary_index,
        sys.name, pnames, diagnostics, now())
end

function _param_name_tuple(sys::ContinuousODE, primary_index::Int, secondary_index::Int)
    np = length(sys.param_names)
    pname = 1 <= primary_index <= np ? sys.param_names[primary_index] : Symbol("p", primary_index)
    sname = 1 <= secondary_index <= np ? sys.param_names[secondary_index] : Symbol("p", secondary_index)
    return (pname, sname)
end
