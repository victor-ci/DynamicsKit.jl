# Codimension-two points on a `Codim2ContinuationResult`, found at the zeros of test functions along the curve.

const _CODIM2_SPECIAL_POINT_KINDS =
    (:cusp, :generalized_flip, :fold_flip, :resonance_1_1, :resonance_1_2, :bautin)

# The kind of point where the coefficient of the codimension-one normal form vanishes on each kind of curve.
const _C2SP_COEFFICIENT_KINDS = Dict(:fold => :cusp, :pd => :generalized_flip, :ns => :bautin)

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
                      have_mult::Bool)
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
                              collect(Float64, state), mult, 0.0,
                              result.period, false, :interpolated, nothing)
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

# --- detectors ---

# Coefficient of the codimension-one normal form at every sample, NaN where it cannot be computed. A sample on the
# special point has a coefficient near zero and the status `:degenerate`.
function _c2sp_coefficients(sys::DynamicalSystem, result::Codim2ContinuationResult, params_at; nf_kw...)
    n = length(result.primary_values)
    values = fill(NaN, n)
    nfs = Vector{Union{Nothing, MapNormalForm}}(nothing, n)
    for j in 1:n
        params = params_at(result.primary_values[j], result.secondary_values[j])
        state = collect(Float64, result.states[:, j])
        all(isfinite, state) && all(isfinite, params) || continue
        nf = try
            map_normal_form(sys, result.bifurcation_kind, state, params; period=result.period, nf_kw...)
        catch err
            err isa InterruptException && rethrow()
            continue
        end
        nfs[j] = nf
        nf.coefficient !== nothing && nf.status in (:ok, :degenerate) && (values[j] = nf.coefficient)
    end
    return values, nfs
end

# Changes of sign between two samples j and j + 1 that pass `accept(j)`, and samples within `test_tolerance` of zero. Of
# consecutive ones the smallest counts. If all samples are that small, there is no point.
function _c2sp_zeros(kind::Symbol, result::Codim2ContinuationResult, values::Vector{Float64},
                     test_tolerance::Float64; nfs=fill(nothing, length(values)), accept=Returns(true))
    have_mult = _c2sp_have_multipliers(result)
    points = Codim2SpecialPoint[]
    near_zero(j) = abs(values[j]) <= test_tolerance
    all(j -> isnan(values[j]) || near_zero(j), eachindex(values)) && return points
    start = 1
    while start <= length(values)
        stop = start
        while stop < length(values) && near_zero(start) && near_zero(stop + 1)
            stop += 1
        end
        if near_zero(start)
            j = start - 1 + argmin(abs.(values[start:stop]))
            push!(points, _c2sp_sample(kind, result, j, values[j], have_mult, nfs[j]))
        end
        start = stop + 1
    end
    for j in 1:(length(values) - 1)
        lo, hi = values[j], values[j + 1]
        abs(lo) > test_tolerance && abs(hi) > test_tolerance && lo * hi < 0 && accept(j) || continue
        push!(points, _c2sp_interp(kind, result, j, lo / (lo - hi), have_mult))
    end
    return points
end

# A cusp is a zero of the fold coefficient b; a turning point of the curve in one parameter is no cusp. The sign of b
# depends on the orientation of the eigenvector, which can jump where its largest component changes. A change of sign
# therefore counts only if |b| falls towards it from both sides. This needs samples outside the bracket on both sides,
# so the first and the last sample pair never pass.
function _c2sp_cusp_valley(bs::Vector{Float64}, j::Int)
    (j > 1 && j + 2 <= length(bs)) || return false
    return abs(bs[j]) < abs(bs[j - 1]) && abs(bs[j + 1]) < abs(bs[j + 2])
end

# The tracked multiplier stays at -1 (:pd) or +1 (:fold), so the test looks for a second one at the other value.
function _c2sp_detect_fold_flip(result::Codim2ContinuationResult, test_tolerance::Float64)
    result.bifurcation_kind in (:pd, :fold) && _c2sp_have_multipliers(result) &&
        all(m -> length(m) >= 2, result.multipliers) || return Codim2SpecialPoint[]
    shift = result.bifurcation_kind === :pd ? -1 : 1
    phis = [real(prod(m .+ shift)) for m in result.multipliers]
    return _c2sp_zeros(:fold_flip, result, phis, test_tolerance)
end

# sin(θ/2) and cos(θ/2) vanish exactly at θ = 2πk and θ = π + 2πk, also when the continued angle leaves (-π, π].
function _c2sp_detect_resonances(result::Codim2ContinuationResult, kinds, test_tolerance::Float64)
    _c2sp_have_phase_angles(result) || return Codim2SpecialPoint[]
    points = Codim2SpecialPoint[]
    for (kind, test) in ((:resonance_1_1, sin), (:resonance_1_2, cos))
        kind in kinds && append!(points, _c2sp_zeros(kind, result, test.(result.phase_angles ./ 2), test_tolerance))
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

function _c2sp_attach_codim2_normal_forms(sys::DynamicalSystem, points::Vector{Codim2SpecialPoint}, params_at,
                                          test_tolerance::Float64; nf_kw...)
    return map(points) do point
        params = point.kind in values(_C2SP_COEFFICIENT_KINDS) ?
            params_at(point.primary_param, point.secondary_param) : Float64[]
        # A sample was accepted because its coefficient is within `test_tolerance` of zero.
        coefficient_tol = point.status === :sampled ? test_tolerance : _CODIM2_COEFFICIENT_TOL
        nf = codim2_normal_form(sys, point.kind, point.state, params; period=point.period,
                                multipliers=point.multipliers, coefficient_tol=coefficient_tol, nf_kw...)
        _c2sp_with_codim2_normal_form(point, nf)
    end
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

A sample of the curve whose test value is within `test_tolerance` of zero is returned with status `:sampled`; of
several consecutive ones, only the one closest to zero. If all samples are within the tolerance, no point is returned.
A change of sign between two samples is interpolated linearly (`:interpolated`); such a point has
`normal_form = nothing`, because the coefficients of its neighbours are not zero. No point is corrected further, so
`converged` is `false`.

Between the first two and the last two samples a cusp is found only as a sampled point, so extend the curve if one
is suspected at its end. `codim2_normal_form` is applied to every point for which the needed data are given, for a
sampled point with `coefficient_tol = test_tolerance`. An interpolated point is often not close enough to the zero; its
normal form then has the status `:not_codim2`.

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

    pidx    = param_index
    sidx    = second_param_index
    linked1 = collect(Int, linked_param_indices)
    linked2 = collect(Int, second_linked_param_indices)

    params_ready = !isempty(base_params) && pidx > 0 && sidx > 0
    base = params_ready ? _resolve_params(sys, base_params, [pidx; linked1; sidx; linked2]) : Float64[]

    coefficient_kind = get(_C2SP_COEFFICIENT_KINDS, result.bifurcation_kind, nothing)
    explicit_detect && !params_ready && coefficient_kind in detect_syms && throw(ArgumentError(
        "codim2_special_points: detect=[$(repr(coefficient_kind))] was explicitly requested on a " *
        "$(repr(result.bifurcation_kind)) locus but base_params, param_index, and second_param_index are " *
        "required for normal-form coefficient evaluation."))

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

    params_at(p1, p2) = inject_param(inject_param(base, pidx, p1, linked1), sidx, p2, linked2)

    all_points = Codim2SpecialPoint[]
    if params_ready && coefficient_kind in detect_syms
        values, nfs = _c2sp_coefficients(sys, result, params_at; nf_kw...)
        accept = coefficient_kind === :cusp ? (j -> _c2sp_cusp_valley(values, j)) : Returns(true)
        append!(all_points, _c2sp_zeros(coefficient_kind, result, values, test_tolerance; nfs=nfs, accept=accept))
    end
    :fold_flip in detect_syms && append!(all_points, _c2sp_detect_fold_flip(result, test_tolerance))
    append!(all_points, _c2sp_detect_resonances(result, detect_syms, test_tolerance))

    all_points = _c2sp_attach_codim2_normal_forms(sys, all_points, params_at, test_tolerance; nf_kw...)
    return _c2sp_deduplicate(all_points, duplicate_primary_tol, duplicate_secondary_tol)
end
