# Codimension-two points on a `Codim2ContinuationResult`, found at the zeros of test functions along the curve.

const _CODIM2_SPECIAL_POINT_KINDS =
    (:cusp, :generalized_flip, :fold_flip, :resonance_1_1, :resonance_1_2, :bautin)

# --- test-function helpers ---

# The tracked multiplier stays at -1 (:pd) or +1 (:fold), so the test looks for a second one at the other value.
_c2sp_fold_det(mult) = real(prod(z -> z - 1, mult))  # zero when a multiplier crosses +1
_c2sp_pd_det(mult)   = real(prod(z -> z + 1, mult))  # zero when a multiplier crosses −1

function _c2sp_fold_flip_phi(locus_kind::Symbol, mult::AbstractVector{<:Number})
    isempty(mult) && return NaN
    locus_kind === :pd   && return _c2sp_fold_det(mult)
    locus_kind === :fold && return _c2sp_pd_det(mult)
    return NaN
end

# --- data-availability guards ---

function _c2sp_have_multipliers(result::Codim2ContinuationResult)
    n = length(result.primary_values)
    length(result.multipliers) == n || return false
    n > 0 || return false
    multiplier_count = length(first(result.multipliers))
    multiplier_count > 0 || return false
    all(m -> length(m) == multiplier_count &&
             all(v -> isfinite(real(v)) && isfinite(imag(v)), m), result.multipliers)
end

function _c2sp_have_phase_angles(result::Codim2ContinuationResult)
    result.bifurcation_kind === :ns || return false
    n = length(result.primary_values)
    length(result.phase_angles) == n || return false
    any(isfinite, result.phase_angles)
end

# --- parameter reconstruction ---

function _c2sp_sample_params(result::Codim2ContinuationResult, j::Int,
                              base::Vector{Float64},
                              pidx::Int, linked1::Vector{Int},
                              sidx::Int, linked2::Vector{Int})
    pv = inject_param(base, pidx, result.primary_values[j], linked1)
    return inject_param(pv, sidx, result.secondary_values[j], linked2)
end

function _c2sp_point_params(point::Codim2SpecialPoint,
                            base::Vector{Float64},
                            pidx::Int, linked1::Vector{Int},
                            sidx::Int, linked2::Vector{Int})
    pv = inject_param(base, pidx, point.primary_param, linked1)
    return inject_param(pv, sidx, point.secondary_param, linked2)
end

function _c2sp_with_codim2_normal_form(point::Codim2SpecialPoint,
                                       nf::Union{Nothing, Codim2NormalForm})
    return Codim2SpecialPoint(
        point.kind,
        point.locus_kind,
        point.primary_param,
        point.secondary_param,
        point.state,
        point.multipliers,
        point.test_value,
        point.period,
        point.converged,
        point.status,
        point.normal_form,
        nf,
    )
end

# --- interpolation helper ---

function _c2sp_interp(kind::Symbol,
                      result::Codim2ContinuationResult,
                      lo::Int,
                      alpha::Float64,
                      test_val::Float64,
                      have_mult::Bool,
                      nf::Union{Nothing, MapNormalForm}=nothing)
    alpha = clamp(alpha, 0.0, 1.0)
    hi = lo + 1
    p1 = (1 - alpha) * result.primary_values[lo]   + alpha * result.primary_values[hi]
    p2 = (1 - alpha) * result.secondary_values[lo] + alpha * result.secondary_values[hi]
    state = (1 - alpha) .* result.states[:, lo] .+ alpha .* result.states[:, hi]
    mult = if have_mult
        ComplexF64[(1 - alpha) * result.multipliers[lo][k] + alpha * result.multipliers[hi][k]
                   for k in eachindex(result.multipliers[lo])]
    else
        ComplexF64[]
    end
    return Codim2SpecialPoint(kind, result.bifurcation_kind, p1, p2,
                              collect(Float64, state), mult, test_val,
                              result.period, false, :interpolated, nf)
end

function _c2sp_sample(kind::Symbol,
                      result::Codim2ContinuationResult,
                      index::Int,
                      test_val::Float64,
                      have_mult::Bool,
                      nf::Union{Nothing, MapNormalForm}=nothing)
    mult = have_mult ? copy(result.multipliers[index]) : ComplexF64[]
    return Codim2SpecialPoint(
        kind,
        result.bifurcation_kind,
        result.primary_values[index],
        result.secondary_values[index],
        collect(Float64, result.states[:, index]),
        mult,
        test_val,
        result.period,
        false,
        :sampled,
        nf,
    )
end

# --- per-kind detectors ---

# A cusp is a zero of the fold coefficient b; a turning point of the curve in one parameter is no cusp. The sign of b
# depends on the orientation of the eigenvector, which can jump where its largest component changes. A change of sign
# therefore counts only if |b| falls towards it from both sides.
function _c2sp_detect_cusp(sys::DynamicalSystem,
                            result::Codim2ContinuationResult,
                            base::Vector{Float64},
                            pidx::Int, linked1::Vector{Int},
                            sidx::Int, linked2::Vector{Int};
                            test_tolerance::Float64,
                            normal_form_fd_step::Float64,
                            solver, reltol, abstol, tmax, min_crossing_time)
    result.bifurcation_kind === :fold || return Codim2SpecialPoint[]
    n = length(result.primary_values)
    n >= 2 || return Codim2SpecialPoint[]

    have_mult = _c2sp_have_multipliers(result)
    bs  = Vector{Union{Float64, Nothing}}(nothing, n)
    nfs = Vector{Union{Nothing, MapNormalForm}}(nothing, n)
    for j in 1:n
        params_j = _c2sp_sample_params(result, j, base, pidx, linked1, sidx, linked2)
        state_j  = collect(Float64, result.states[:, j])
        all(isfinite, state_j) && all(isfinite, params_j) || continue
        nf = try
            map_normal_form(sys, :fold, state_j, params_j;
                            period=result.period,
                            normal_form_fd_step=normal_form_fd_step,
                            solver=solver, reltol=reltol, abstol=abstol,
                            tmax=tmax, min_crossing_time=min_crossing_time)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        nfs[j] = nf
        # A sample on the cusp has b ≈ 0 and status :degenerate.
        bs[j] = (nf !== nothing && nf.coefficient !== nothing &&
                  nf.status in (:ok, :degenerate)) ? nf.coefficient : nothing
    end

    points = Codim2SpecialPoint[]
    for j in 1:n
        bs[j] !== nothing || continue
        abs(bs[j]::Float64) <= test_tolerance || continue
        push!(points, _c2sp_sample(:cusp, result, j, bs[j]::Float64, have_mult, nfs[j]))
    end
    for j in 1:(n - 1)
        (bs[j] !== nothing && bs[j + 1] !== nothing) || continue
        b_lo, b_hi = bs[j]::Float64, bs[j + 1]::Float64
        (abs(b_lo) > test_tolerance && abs(b_hi) > test_tolerance) || continue
        b_lo * b_hi < 0 || continue
        _c2sp_cusp_valley(bs, j) || continue
        alpha = b_lo / (b_lo - b_hi)
        push!(points, _c2sp_interp(:cusp, result, j, alpha, 0.0, have_mult, nothing))
    end
    return points
end

# Needs samples outside the bracket on both sides, so the first and the last sample pair never pass.
function _c2sp_cusp_valley(bs::Vector{Union{Float64, Nothing}}, j::Int)
    (j > 1 && j + 2 <= length(bs)) || return false
    (bs[j - 1] !== nothing && bs[j + 2] !== nothing) || return false
    return abs(bs[j]::Float64) < abs(bs[j - 1]::Float64) &&
           abs(bs[j + 1]::Float64) < abs(bs[j + 2]::Float64)
end

function _c2sp_detect_fold_flip(result::Codim2ContinuationResult, test_tolerance::Float64)
    result.bifurcation_kind in (:pd, :fold) || return Codim2SpecialPoint[]
    _c2sp_have_multipliers(result) || return Codim2SpecialPoint[]
    n = length(result.primary_values)
    n >= 2 || return Codim2SpecialPoint[]

    all(m -> length(m) >= 2, result.multipliers) || return Codim2SpecialPoint[]

    lk = result.bifurcation_kind
    phis = [_c2sp_fold_flip_phi(lk, result.multipliers[j]) for j in 1:n]
    points = Codim2SpecialPoint[]
    for j in 1:n
        isfinite(phis[j]) || continue
        abs(phis[j]) <= test_tolerance || continue
        push!(points, _c2sp_sample(:fold_flip, result, j, phis[j], true))
    end
    for j in 1:(n - 1)
        (isfinite(phis[j]) && isfinite(phis[j + 1])) || continue
        (abs(phis[j]) > test_tolerance && abs(phis[j + 1]) > test_tolerance) || continue
        phis[j] * phis[j + 1] < 0 || continue
        alpha = phis[j] / (phis[j] - phis[j + 1])
        push!(points, _c2sp_interp(:fold_flip, result, j, alpha, 0.0, true))
    end
    return points
end

# sin(θ/2) and cos(θ/2) vanish exactly at θ = 2πk and θ = π + 2πk, also when the continued angle leaves (-π, π].
function _c2sp_detect_resonances(result::Codim2ContinuationResult,
                                  want_11::Bool, want_12::Bool,
                                  test_tolerance::Float64)
    (want_11 || want_12) || return Codim2SpecialPoint[]
    result.bifurcation_kind === :ns || return Codim2SpecialPoint[]
    _c2sp_have_phase_angles(result) || return Codim2SpecialPoint[]

    n = length(result.primary_values)
    n >= 2 || return Codim2SpecialPoint[]

    have_mult = _c2sp_have_multipliers(result)
    theta = result.phase_angles
    points = Codim2SpecialPoint[]

    if want_11
        phi = sin.(theta ./ 2)
        for j in 1:n
            isfinite(phi[j]) || continue
            abs(phi[j]) <= test_tolerance || continue
            push!(points, _c2sp_sample(:resonance_1_1, result, j, phi[j], have_mult))
        end
        for j in 1:(n - 1)
            (isfinite(theta[j]) && isfinite(theta[j + 1])) || continue
            (abs(phi[j]) > test_tolerance && abs(phi[j + 1]) > test_tolerance) || continue
            phi[j] * phi[j + 1] < 0 || continue
            alpha = phi[j] / (phi[j] - phi[j + 1])
            push!(points, _c2sp_interp(:resonance_1_1, result, j, alpha,
                                       0.0, have_mult))
        end
    end

    if want_12
        phi = cos.(theta ./ 2)
        for j in 1:n
            isfinite(phi[j]) || continue
            abs(phi[j]) <= test_tolerance || continue
            push!(points, _c2sp_sample(:resonance_1_2, result, j, phi[j], have_mult))
        end
        for j in 1:(n - 1)
            (isfinite(theta[j]) && isfinite(theta[j + 1])) || continue
            (abs(phi[j]) > test_tolerance && abs(phi[j + 1]) > test_tolerance) || continue
            phi[j] * phi[j + 1] < 0 || continue
            alpha = phi[j] / (phi[j] - phi[j + 1])
            push!(points, _c2sp_interp(:resonance_1_2, result, j, alpha,
                                       0.0, have_mult))
        end
    end
    return points
end

function _c2sp_detect_generalized_flip(sys::DynamicalSystem,
                                        result::Codim2ContinuationResult,
                                        base::Vector{Float64},
                                        pidx::Int, linked1::Vector{Int},
                                        sidx::Int, linked2::Vector{Int};
                                        test_tolerance::Float64,
                                        normal_form_fd_step::Float64,
                                        solver, reltol, abstol, tmax, min_crossing_time)
    result.bifurcation_kind === :pd || return Codim2SpecialPoint[]
    n = length(result.primary_values)
    n >= 2 || return Codim2SpecialPoint[]

    have_mult = _c2sp_have_multipliers(result)
    cs  = Vector{Union{Float64, Nothing}}(nothing, n)
    nfs = Vector{Union{Nothing, MapNormalForm}}(nothing, n)
    for j in 1:n
        params_j = _c2sp_sample_params(result, j, base, pidx, linked1, sidx, linked2)
        state_j  = collect(Float64, result.states[:, j])
        all(isfinite, state_j) && all(isfinite, params_j) || continue
        nf = try
            map_normal_form(sys, :pd, state_j, params_j;
                            period=result.period,
                            normal_form_fd_step=normal_form_fd_step,
                            solver=solver, reltol=reltol, abstol=abstol,
                            tmax=tmax, min_crossing_time=min_crossing_time)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        nfs[j] = nf
        cs[j] = (nf !== nothing && nf.status === :ok &&
                  nf.coefficient !== nothing) ? nf.coefficient : nothing
    end

    points = Codim2SpecialPoint[]
    for j in 1:n
        cs[j] !== nothing || continue
        abs(cs[j]::Float64) <= test_tolerance || continue
        push!(points, _c2sp_sample(
            :generalized_flip, result, j, cs[j]::Float64, have_mult, nfs[j]))
    end
    for j in 1:(n - 1)
        (cs[j] !== nothing && cs[j + 1] !== nothing) || continue
        c_lo, c_hi = cs[j]::Float64, cs[j + 1]::Float64
        (abs(c_lo) > test_tolerance && abs(c_hi) > test_tolerance) || continue
        c_lo * c_hi < 0 || continue
        alpha = c_lo / (c_lo - c_hi)
        push!(points, _c2sp_interp(:generalized_flip, result, j, alpha, 0.0,
                                   have_mult, nothing))
    end
    return points
end

function _c2sp_detect_bautin(sys::DynamicalSystem,
                              result::Codim2ContinuationResult,
                              base::Vector{Float64},
                              pidx::Int, linked1::Vector{Int},
                              sidx::Int, linked2::Vector{Int};
                              test_tolerance::Float64,
                              normal_form_fd_step::Float64,
                              solver, reltol, abstol, tmax, min_crossing_time)
    result.bifurcation_kind === :ns || return Codim2SpecialPoint[]
    n = length(result.primary_values)
    n >= 2 || return Codim2SpecialPoint[]

    have_mult = _c2sp_have_multipliers(result)
    ds  = Vector{Union{Float64, Nothing}}(nothing, n)
    nfs = Vector{Union{Nothing, MapNormalForm}}(nothing, n)
    for j in 1:n
        params_j = _c2sp_sample_params(result, j, base, pidx, linked1, sidx, linked2)
        state_j  = collect(Float64, result.states[:, j])
        all(isfinite, state_j) && all(isfinite, params_j) || continue
        nf = try
            map_normal_form(sys, :ns, state_j, params_j;
                            period=result.period,
                            normal_form_fd_step=normal_form_fd_step,
                            solver=solver, reltol=reltol, abstol=abstol,
                            tmax=tmax, min_crossing_time=min_crossing_time)
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
        nfs[j] = nf
        ds[j] = (nf !== nothing && nf.status === :ok &&
                  nf.coefficient !== nothing) ? nf.coefficient : nothing
    end

    points = Codim2SpecialPoint[]
    for j in 1:n
        ds[j] !== nothing || continue
        abs(ds[j]::Float64) <= test_tolerance || continue
        push!(points, _c2sp_sample(:bautin, result, j, ds[j]::Float64, have_mult, nfs[j]))
    end
    for j in 1:(n - 1)
        (ds[j] !== nothing && ds[j + 1] !== nothing) || continue
        d_lo, d_hi = ds[j]::Float64, ds[j + 1]::Float64
        (abs(d_lo) > test_tolerance && abs(d_hi) > test_tolerance) || continue
        d_lo * d_hi < 0 || continue
        alpha = d_lo / (d_lo - d_hi)
        push!(points, _c2sp_interp(:bautin, result, j, alpha, 0.0, have_mult, nothing))
    end
    return points
end

# --- deduplication ---

function _c2sp_deduplicate(points::Vector{Codim2SpecialPoint},
                            dup_p1::Float64, dup_p2::Float64)
    isempty(points) && return points
    sorted = sort(points;
                  by = pt -> (String(pt.kind), pt.secondary_param, pt.primary_param))
    out = Codim2SpecialPoint[sorted[1]]
    for i in 2:length(sorted)
        prev = out[end]
        curr = sorted[i]
        is_duplicate = curr.kind === prev.kind &&
            abs(curr.primary_param   - prev.primary_param)   <= dup_p1 &&
            abs(curr.secondary_param - prev.secondary_param) <= dup_p2
        if !is_duplicate
            push!(out, curr)
            continue
        end

        if curr.status === :sampled &&
           (prev.status !== :sampled || abs(curr.test_value) < abs(prev.test_value))
            out[end] = curr
        end
    end
    return out
end

function _c2sp_attach_codim2_normal_forms(sys::DynamicalSystem,
                                          points::Vector{Codim2SpecialPoint},
                                          base::Vector{Float64},
                                          pidx::Int, linked1::Vector{Int},
                                          sidx::Int, linked2::Vector{Int},
                                          params_ready::Bool;
                                          normal_form_fd_step::Float64,
                                          solver, reltol, abstol, tmax, min_crossing_time)
    isempty(points) && return points
    out = Codim2SpecialPoint[]
    for point in points
        needs_params = point.kind in (:cusp, :generalized_flip, :bautin)
        if needs_params && !params_ready
            push!(out, point)
            continue
        end
        params = needs_params ?
            _c2sp_point_params(point, base, pidx, linked1, sidx, linked2) :
            Float64[]
        nf = codim2_normal_form(
            sys,
            point.kind,
            point.state,
            params;
            period=point.period,
            multipliers=point.multipliers,
            normal_form_fd_step=normal_form_fd_step,
            solver=solver,
            reltol=reltol,
            abstol=abstol,
            tmax=tmax,
            min_crossing_time=min_crossing_time,
        )
        push!(out, _c2sp_with_codim2_normal_form(point, nf))
    end
    return out
end

# --- public API ---

"""
    codim2_special_points(sys, result::Codim2ContinuationResult; kwargs...) -> Vector{Codim2SpecialPoint}

Find the codimension-two points on a curve computed by `codim2_curve` with `engine=:defining_system`.

| Kind | Curve | Test function | Needs |
|---|---|---|---|
| `:cusp` | `:fold` | fold coefficient `b` | parameters |
| `:generalized_flip` | `:pd` | flip coefficient `c` | parameters |
| `:bautin` | `:ns` | Neimark-Sacker coefficient `d` | parameters |
| `:fold_flip` | `:pd`, `:fold` | `∏(μ - 1)`, `∏(μ + 1)` | `curve_diagnostics=true` |
| `:resonance_1_1`, `:resonance_1_2` | `:ns` | `sin(θ/2)`, `cos(θ/2)`, `θ` the multiplier angle | |

A sample of the curve whose test value is within `test_tolerance` of zero is returned with status `:sampled`. A change
of sign between two samples is interpolated linearly (`:interpolated`); such a point has `normal_form = nothing`,
because the coefficients of its neighbours are not zero. No point is corrected further, so `converged` is `false`.
For `:generalized_flip` and `:bautin`, a sample whose coefficient is within 1e-8 of zero is skipped.

Between the first two and the last two samples a cusp is found only as a sampled point, so extend the curve if one
is suspected at its end. `codim2_normal_form` is applied to every point for which the needed data are given.

# Keyword arguments
Selected keywords:
- `detect`: the kinds to look for. With `nothing`, kinds without the needed data are skipped. An error is thrown if a
  requested kind needs parameters that are not given; a kind that does not belong to the curve is ignored.
- `base_params`, `param_index`, `second_param_index`: full parameter vector and the two indices of the curve.
- `linked_param_indices`, `second_linked_param_indices`: as in `Codim2Config`.
- `normal_form_fd_step`: difference step for flows; for maps the radius of the `:bautin` fit.
- `solver`, `reltol`, `abstol`, `tmax`, `min_crossing_time`: used for flows only.
"""
function codim2_special_points(
        sys::DynamicalSystem,
        result::Codim2ContinuationResult;
        detect                       = nothing,
        base_params::AbstractVector{<:Real}   = Float64[],
        param_index::Int             = 0,
        second_param_index::Int      = 0,
        linked_param_indices::AbstractVector{<:Integer}        = Int[],
        second_linked_param_indices::AbstractVector{<:Integer} = Int[],
        duplicate_primary_tol::Float64   = 1e-7,
        duplicate_secondary_tol::Float64 = 1e-7,
        test_tolerance::Float64          = 1e-5,
        normal_form_fd_step::Float64 = 3e-3,
        solver                       = Tsit5(),
        reltol::Float64              = 1e-9,
        abstol::Float64              = 1e-9,
        tmax::Union{Nothing, Float64} = nothing,
        min_crossing_time::Float64   = 1e-6,
)
    result.engine === :defining_system || throw(ArgumentError(
        "codim2_special_points requires a result from engine=:defining_system; " *
        "got $(repr(result.engine))."))

    n = length(result.primary_values)
    n >= 2 || return Codim2SpecialPoint[]

    length(result.secondary_values) == n || throw(ArgumentError(
        "codim2_special_points: primary_values and secondary_values have different lengths."))
    size(result.states, 2) == n || throw(ArgumentError(
        "codim2_special_points: states matrix must have $(n) columns."))

    explicit_detect = detect !== nothing
    local detect_syms::Vector{Symbol}
    if !explicit_detect
        detect_syms = collect(Symbol, _CODIM2_SPECIAL_POINT_KINDS)
    else
        isempty(detect) && return Codim2SpecialPoint[]
        detect_syms = Symbol[Symbol(k) for k in detect]
        for kind in detect_syms
            kind in _CODIM2_SPECIAL_POINT_KINDS || throw(ArgumentError(
                "codim2_special_points: unsupported detect kind $(repr(kind)). " *
                "Valid: $(join(_CODIM2_SPECIAL_POINT_KINDS, ", "))."))
        end
    end

    duplicate_primary_tol   >= 0 || throw(ArgumentError("duplicate_primary_tol must be non-negative."))
    duplicate_secondary_tol >= 0 || throw(ArgumentError("duplicate_secondary_tol must be non-negative."))
    test_tolerance > 0 || throw(ArgumentError("test_tolerance must be positive."))
    normal_form_fd_step > 0 || throw(ArgumentError("normal_form_fd_step must be positive."))

    base    = collect(Float64, base_params)
    pidx    = param_index
    sidx    = second_param_index
    linked1 = collect(Int, linked_param_indices)
    linked2 = collect(Int, second_linked_param_indices)

    params_ready = !isempty(base) && pidx > 0 && sidx > 0

    if explicit_detect && !params_ready
        :cusp in detect_syms && result.bifurcation_kind === :fold &&
            throw(ArgumentError(
                "codim2_special_points: detect=[:cusp] was explicitly requested on a " *
                ":fold locus but base_params, param_index, and second_param_index are " *
                "required for normal-form coefficient evaluation."))
        :generalized_flip in detect_syms && result.bifurcation_kind === :pd &&
            throw(ArgumentError(
                "codim2_special_points: detect=[:generalized_flip] was explicitly requested " *
                "on a :pd locus but base_params, param_index, and second_param_index are " *
                "required for normal-form coefficient evaluation."))
        :bautin in detect_syms && result.bifurcation_kind === :ns &&
            throw(ArgumentError(
                "codim2_special_points: detect=[:bautin] was explicitly requested on a " *
                ":ns locus but base_params, param_index, and second_param_index are " *
                "required for normal-form coefficient evaluation."))
    end

    if params_ready
        primary_indices = [pidx; linked1]
        secondary_indices = [sidx; linked2]
        all(index -> 1 <= index <= length(base), primary_indices) || throw(ArgumentError(
            "codim2_special_points: primary and linked parameter indices must lie within " *
            "1:$(length(base)); got $(primary_indices)."))
        all(index -> 1 <= index <= length(base), secondary_indices) || throw(ArgumentError(
            "codim2_special_points: secondary and linked parameter indices must lie within " *
            "1:$(length(base)); got $(secondary_indices)."))
        length(unique(primary_indices)) == length(primary_indices) || throw(ArgumentError(
            "codim2_special_points: primary parameter indices must be unique; got $(primary_indices)."))
        length(unique(secondary_indices)) == length(secondary_indices) || throw(ArgumentError(
            "codim2_special_points: secondary parameter indices must be unique; got $(secondary_indices)."))
        isempty(intersect(primary_indices, secondary_indices)) || throw(ArgumentError(
            "codim2_special_points: primary and secondary parameter roles must not overlap; " *
            "got primary=$(primary_indices), secondary=$(secondary_indices)."))
    end

    nf_kw = (normal_form_fd_step=normal_form_fd_step, solver=solver,
             reltol=reltol, abstol=abstol, tmax=tmax, min_crossing_time=min_crossing_time)

    all_points = Codim2SpecialPoint[]

    if :cusp in detect_syms && params_ready
        append!(all_points,
                _c2sp_detect_cusp(sys, result, base, pidx, linked1,
                                   sidx, linked2;
                                   test_tolerance=test_tolerance, nf_kw...))
    end

    :fold_flip in detect_syms &&
        append!(all_points, _c2sp_detect_fold_flip(result, test_tolerance))

    if (:resonance_1_1 in detect_syms) || (:resonance_1_2 in detect_syms)
        append!(all_points,
                _c2sp_detect_resonances(result,
                                         :resonance_1_1 in detect_syms,
                                         :resonance_1_2 in detect_syms,
                                         test_tolerance))
    end

    if :generalized_flip in detect_syms && params_ready
        append!(all_points,
                _c2sp_detect_generalized_flip(sys, result, base, pidx, linked1,
                                               sidx, linked2;
                                               test_tolerance=test_tolerance, nf_kw...))
    end

    if :bautin in detect_syms && params_ready
        append!(all_points,
                _c2sp_detect_bautin(sys, result, base, pidx, linked1,
                                     sidx, linked2;
                                     test_tolerance=test_tolerance, nf_kw...))
    end

    all_points = _c2sp_attach_codim2_normal_forms(
        sys, all_points, base, pidx, linked1, sidx, linked2, params_ready;
        normal_form_fd_step=normal_form_fd_step, solver=solver, reltol=reltol,
        abstol=abstol, tmax=tmax, min_crossing_time=min_crossing_time)
    return _c2sp_deduplicate(all_points, duplicate_primary_tol, duplicate_secondary_tol)
end
