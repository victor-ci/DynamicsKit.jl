# --- Descriptor types ---

"""
    AffineModeSpec(A, b; duration=nothing, boundary=nothing, events=SwitchingEvent[])

One mode of a piecewise-linear switching circuit, in which the state follows `dx/dt = A x + b`.

- `A`, `b`: a constant `SMatrix` and `SVector`, or functions `p -> matrix` and `p -> vector`.
- `duration`: function `(x, p) -> time` of the state at the start of the mode, limited to the remaining part of
  the period. The last mode has `nothing` and lasts until the end of the period.
- `boundary`: optional function `(x, p) -> SVector` that replaces the state at the end of the mode, for example
  to set the current exactly to its reference. In all modes but the last it is applied only when the duration
  was not limited.
- `events`: `SwitchingEvent`s of the border that ends this mode.
"""
struct AffineModeSpec{A, B, D, G}
    A_fn::A
    b_fn::B
    duration_fn::D
    boundary_fn::G
    events::Vector{SwitchingEvent}
end

function AffineModeSpec(A, b;
                        duration=nothing,
                        boundary=nothing,
                        events::AbstractVector{SwitchingEvent}=SwitchingEvent[])
    AffineModeSpec{typeof(A), typeof(b), typeof(duration), typeof(boundary)}(
        A, b, duration, boundary, collect(SwitchingEvent, events))
end

"""
    SwitchingCircuitDescription(modes, period; param_names=Symbol[], name="Switching Circuit", state_dim=nothing,
                                default_params=Float64[])

Modes of a switching circuit in the order in which they follow each other in one clock period, for
`switching_map`.

`modes` are `AffineModeSpec`s and `period` is a constant or a function `p -> time`. The state dimension is taken
from the constant matrices and vectors; `state_dim` is needed when all of them are functions. For `default_params` see
[`DiscreteMap`](@ref).
"""
struct SwitchingCircuitDescription{T, M<:Tuple}
    modes::M
    period::T
    param_names::Vector{Symbol}
    name::String
    state_dim::Int
    default_params::Vector{Float64}
end

function SwitchingCircuitDescription(modes, period;
                                     param_names::AbstractVector{Symbol}=Symbol[],
                                     name::AbstractString="Switching Circuit",
                                     state_dim::Union{Integer,Nothing}=nothing,
                                     default_params::AbstractVector=Float64[])
    mode_tuple = Tuple(modes)
    inferred_dim = state_dim === nothing ? nothing : Int(state_dim)
    inferred_dim !== nothing && inferred_dim > 0 ||
        inferred_dim === nothing ||
        throw(ArgumentError("SwitchingCircuitDescription: state_dim must be positive; got $state_dim."))
    for (index, mode) in enumerate(mode_tuple)
        mode isa AffineModeSpec ||
           throw(ArgumentError(
               "SwitchingCircuitDescription: mode $index is not an AffineModeSpec."))
        mode_dim = _sw_mode_state_dim(mode)
        if mode_dim !== nothing
           if inferred_dim === nothing
               inferred_dim = mode_dim
           elseif inferred_dim != mode_dim
               throw(ArgumentError(
                   "SwitchingCircuitDescription: mode $index has dimension $mode_dim, expected $inferred_dim."))
           end
        end
    end
    inferred_dim === nothing &&
        throw(ArgumentError(
            "SwitchingCircuitDescription: could not infer state dimension; pass state_dim explicitly."))
    SwitchingCircuitDescription{typeof(period), typeof(mode_tuple)}(
        mode_tuple, period,
        collect(Symbol, param_names), String(name), inferred_dim, collect(Float64, default_params))
end

# --- Evaluation helpers ---

_sw_A(A_fn::AbstractMatrix, p) = A_fn
_sw_A(A_fn, p)                 = A_fn(p)

_sw_b(b_fn::AbstractVector, p) = b_fn
_sw_b(b_fn, p)                 = b_fn(p)

_sw_period(T_val::Real, p) = T_val
_sw_period(T_fn, p)        = T_fn(p)

_sw_duration(fn, x, p) = fn(x, p)
function _sw_duration(::Nothing, x, p)
    error("BUG: _sw_duration called on a final mode (duration_fn = nothing)")
end

function _sw_matrix_dim(A::AbstractMatrix)
    size(A, 1) == size(A, 2) ||
        throw(ArgumentError("AffineModeSpec requires a square A matrix; got size $(size(A))."))
    return size(A, 1)
end
_sw_matrix_dim(A) = nothing

_sw_vector_dim(b::AbstractVector) = length(b)
_sw_vector_dim(b) = nothing

function _sw_mode_state_dim(mode::AffineModeSpec)
    a_dim = _sw_matrix_dim(mode.A_fn)
    b_dim = _sw_vector_dim(mode.b_fn)
    if a_dim !== nothing && b_dim !== nothing && a_dim != b_dim
        throw(ArgumentError(
            "AffineModeSpec dimension mismatch: A is $(a_dim)x$(a_dim) but b has length $b_dim."))
    end
    return a_dim === nothing ? b_dim : a_dim
end

_sw_primal(x::Real) = x
_sw_primal(x::ForwardDiff.Dual) = _sw_primal(ForwardDiff.value(x))

function _sw_primal_abs(x)
    return abs(float(_sw_primal(x)))
end

function _sw_one_norm(A::AbstractMatrix)
    isempty(A) && return 0.0
    best = nothing
    for j in axes(A, 2)
        col_sum = nothing
        for i in axes(A, 1)
            value = _sw_primal_abs(A[i, j])
            col_sum = col_sum === nothing ? value : col_sum + value
        end
        best = best === nothing ? col_sum : max(best, col_sum)
    end
    return best
end

function _sw_eye_like(A::AbstractMatrix)
    n = size(A, 1)
    T = eltype(A)
    return Matrix{T}(I, n, n)
end

_sw_eye_like(A::SMatrix{N,N,T}) where {N,T} = SMatrix{N,N,T}(I)

function _sw_coeffs(A::AbstractMatrix, values)
    one_a = one(eltype(A))
    return map(v -> v * one_a, values)
end

const _SW_MATRIX_EXP_PADE13_COEFFS = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
) ./ 64764752532480000.0

# Matrix exponential by scaling and squaring with a Padé(13) approximant. Written out here, because `exp` of
# LinearAlgebra does not accept dual numbers.
function _sw_matrix_exp_pade13(B, s::Int)
    c = _sw_coeffs(B, _SW_MATRIX_EXP_PADE13_COEFFS)
    I_n = _sw_eye_like(B)
    B2 = B * B
    B4 = B2 * B2
    B6 = B4 * B2

    U = B * (B6 * (c[14] * B6 + c[12] * B4 + c[10] * B2) +
             c[8] * B6 + c[6] * B4 + c[4] * B2 + c[2] * I_n)
    V = B6 * (c[13] * B6 + c[11] * B4 + c[9] * B2) +
        c[7] * B6 + c[5] * B4 + c[3] * B2 + c[1] * I_n
    R = (V - U) \ (V + U)
    for _ in 1:s
        R = R * R
    end
    return R
end

# Halves the matrix until its norm is below theta13, the limit of accuracy of the approximant. The norm uses primal
# values, so dual numbers take the same path as ordinary ones.
function _sw_matrix_exp_scale(A)
    norm_A = _sw_one_norm(A)
    theta13 = 5.371920351148152
    s = norm_A <= theta13 ? 0 : max(0, ceil(Int, log2(norm_A / theta13)))
    B = A
    if s > 0
        scale = (one(eltype(A)) + one(eltype(A)))^s
        B = B / scale
    end
    return B, s
end

function _sw_matrix_exp(A::AbstractMatrix)
    size(A, 1) == size(A, 2) ||
        throw(ArgumentError("_sw_matrix_exp requires a square matrix; got size $(size(A))."))
    n = size(A, 1)
    n == 0 && return Matrix{eltype(A)}(undef, 0, 0)

    B, s = _sw_matrix_exp_scale(Matrix(A))
    return _sw_matrix_exp_pade13(B, s)
end

# Without heap allocation: this runs inside the bisection for the switching time in every map iteration.
function _sw_matrix_exp(A::SMatrix{N,N}) where {N}
    B, s = _sw_matrix_exp_scale(A)
    return _sw_matrix_exp_pade13(B, s)
end

# --- n-D affine flow ---

# Solution of dx/dt = A x + b from the exponential of [A b; 0 0]. No equilibrium is needed, so A can be singular.
function _affine_flow_nd(x::SVector{N}, A::SMatrix{N,N}, b::SVector{N}, tau) where {N}
    T = promote_type(eltype(x), eltype(A), eltype(b), typeof(tau))
    M = SMatrix{N + 1, N + 1, T}(ntuple(k -> begin
        i = ((k - 1) % (N + 1)) + 1
        j = ((k - 1) ÷ (N + 1)) + 1
        if j <= N
            i <= N ? A[i, j] * tau : zero(T)
        else
            i <= N ? b[i] * tau : zero(T)
        end
    end, Val((N + 1) * (N + 1))))
    y0 = SVector{N + 1, T}(ntuple(i -> i <= N ? T(x[i]) : one(T), N + 1))
    E = _sw_matrix_exp(M)
    y = E * y0
    return SVector{N}(ntuple(i -> y[i], N))
end

_sw_dual_depth(::Type) = 0
_sw_dual_depth(::Type{<:ForwardDiff.Dual{<:Any, V}}) where {V} = 1 + _sw_dual_depth(V)

# With plain numbers in A and b, the exponential needs no dual numbers, which are slow to compile in a matrix product.
# For n nested dual numbers, the Taylor series in the dual part of tau ends after n terms, so it is exact.
function _affine_flow_nd(x::SVector{N, <:Union{AbstractFloat, ForwardDiff.Dual}}, A::SMatrix{N, N, <:AbstractFloat},
                         b::SVector{N, <:AbstractFloat}, tau::Union{AbstractFloat, ForwardDiff.Dual}) where {N}
    M = vcat(hcat(A, b), zeros(SMatrix{1, N + 1, eltype(A)}))
    tau0 = _sw_primal(tau)
    y = _sw_matrix_exp(M * tau0) * vcat(x, SVector(one(eltype(x))))
    term = y
    for k in 1:_sw_dual_depth(typeof(tau))
        term = (M * term) * ((tau - tau0) / k)
        y = y + term
    end
    return pop(y)
end

_affine_flow_2d(x::SVector{2}, A::SMatrix{2,2}, b::SVector{2}, tau) =
    _affine_flow_nd(x, A, b, tau)

# --- Validation helpers ---

function _sw_check_period(T, desc_name)
    (isfinite(T) && T > zero(T)) ||
        throw(ArgumentError(
            "switching_map ($desc_name): period must be finite and positive; got T = $T."))
end

function _sw_check_raw_duration(tau_raw, k, desc_name)
    isnan(tau_raw) &&
        throw(ArgumentError(
            "switching_map ($desc_name): duration_fn for mode $k returned NaN — check circuit parameters."))
end

# --- Map generator ---

"""
    switching_map(desc::SwitchingCircuitDescription; name=nothing) -> DiscreteMap

Create the stroboscopic map of a switching circuit: the modes of `desc` follow each other within one clock
period, and each one is integrated exactly.

The derivative of the map is exact between the switching borders, provided that the `duration` functions pass on
dual numbers. A duration found by bisection inside such a function loses its dependence on the state, which makes
multipliers and Lyapunov exponents wrong.

An `ArgumentError` is thrown when the map is evaluated with a period that is not positive and finite or with a
duration of `NaN`.
"""
function switching_map(desc::SwitchingCircuitDescription;
                       name::Union{String,Nothing}=nothing)
    sys_name = isnothing(name) ? desc.name : name
    modes    = desc.modes
    n_modes  = length(modes)
    state_dim = desc.state_dim

    n_modes >= 1 ||
        throw(ArgumentError("switching_map: description must contain at least one mode."))

    for (k, mode) in enumerate(modes)
        if k < n_modes
            mode.duration_fn === nothing &&
                throw(ArgumentError(
                    "switching_map: mode $k is an intermediate mode and must have a " *
                    "duration_fn (got nothing)."))
        elseif mode.duration_fn !== nothing
            throw(ArgumentError(
                "switching_map: final mode $k must have duration_fn = nothing because " *
                "it consumes the remaining clock period."))
        end
    end

    desc_name = desc.name
    f = let modes=modes, desc=desc, desc_name=desc_name, state_dim=state_dim
        function (x::SVector{N}, p) where {N}
            N == state_dim ||
                throw(ArgumentError(
                    "switching_map ($desc_name): state dimension mismatch; expected $state_dim, got $N."))
            T         = _sw_period(desc.period, p)
            _sw_check_period(T, desc_name)
            return _sw_apply_modes(x, T, modes, p, desc_name)
        end
    end

    all_events = SwitchingEvent[]
    for mode in modes
        append!(all_events, mode.events)
    end

    DiscreteMap(f, state_dim, desc.param_names, sys_name;
                switching_events=all_events, default_params=desc.default_params)
end

function _sw_sum_indices(x, indices)
    total = zero(eltype(x))
    for idx in indices
        total += x[idx]
    end
    return total
end

function _sw_peak_current_residual(x::SVector{N}, A::SMatrix{N,N}, b::SVector{N},
                                   t, current_indices, iref) where {N}
    y = _affine_flow_nd(x, A, b, t)
    return _sw_sum_indices(y, current_indices) - iref
end

function _sw_peak_current_on_time(x::SVector{N}, p, A_fn, b_fn, T;
                                  reference_index::Int=1,
                                  current_indices=(2, 4),
                                  iterations::Int=72) where {N}
    return _sw_peak_current_on_time(x, p, A_fn, b_fn, T, reference_index, current_indices, iterations)
end

function _sw_peak_current_on_time(x::SVector{N}, p, A_fn, b_fn, T,
                                  reference_index::Int,
                                  current_indices,
                                  iterations::Int) where {N}
    A = SMatrix{N,N}(_sw_A(A_fn, p))
    b = SVector{N}(_sw_b(b_fn, p))
    iref = p[reference_index]
    g0 = _sw_sum_indices(x, current_indices) - iref
    _sw_primal(g0) >= 0 && return zero(T)

    gT = _sw_peak_current_residual(x, A, b, T, current_indices, iref)
    _sw_primal(gT) < 0 && return T + one(T)

    lo = 0.0
    hi = Float64(_sw_primal(T))
    for _ in 1:iterations
        mid = (lo + hi) / 2
        if _sw_primal(_sw_peak_current_residual(x, A, b, mid, current_indices, iref)) >= 0
            hi = mid
        else
            lo = mid
        end
    end

    # Bisection on primal values gives no derivatives. Each Newton step doubles the number of correct Taylor terms.
    tau = hi
    depth = _sw_dual_depth(typeof(gT))
    for _ in 1:max(1, ceil(Int, log2(depth + 1)))
        y = _affine_flow_nd(x, A, b, tau)
        slope = _sw_sum_indices(A * y + b, current_indices)
        abs(Float64(_sw_primal(slope))) <= 10eps(Float64) && return tau
        tau = tau - (_sw_sum_indices(y, current_indices) - iref) / slope
    end
    return tau
end

function _sw_apply_final_mode(xc::SVector{N}, remaining, mode::AffineModeSpec, p) where {N}
    A = SMatrix{N,N}(_sw_A(mode.A_fn, p))
    b = SVector{N}(_sw_b(mode.b_fn, p))
    x_flow = _affine_flow_nd(xc, A, b, remaining)
    return mode.boundary_fn === nothing ? x_flow : mode.boundary_fn(x_flow, p)
end

function _sw_apply_intermediate_mode(xc::SVector{N}, remaining, mode::AffineModeSpec, p, desc_name, mode_index::Int) where {N}
    A = SMatrix{N,N}(_sw_A(mode.A_fn, p))
    b = SVector{N}(_sw_b(mode.b_fn, p))
    tau_raw = mode.duration_fn(xc, p)
    _sw_check_raw_duration(tau_raw, mode_index, desc_name)
    tau = clamp(tau_raw, zero(remaining), remaining)
    x_flow = _affine_flow_nd(xc, A, b, tau)
    xc_next = if mode.boundary_fn !== nothing &&
                 tau_raw >= zero(tau_raw) && tau_raw < remaining
        mode.boundary_fn(x_flow, p)
    else
        x_flow
    end
    return xc_next, remaining - tau
end

function _sw_apply_modes(xc::SVector{N}, remaining, modes::Tuple, p, desc_name) where {N}
    return _sw_apply_modes(xc, remaining, modes, p, desc_name, 1)
end

function _sw_apply_modes(xc::SVector{N}, remaining, modes::Tuple{M}, p, desc_name, mode_index::Int) where {N, M}
    return _sw_apply_final_mode(xc, remaining, first(modes), p)
end

function _sw_apply_modes(xc::SVector{N}, remaining, modes::Tuple{M1, M2, Vararg}, p, desc_name, mode_index::Int) where {N, M1, M2}
    xc_next, remaining_next = _sw_apply_intermediate_mode(xc, remaining, first(modes), p, desc_name, mode_index)
    return _sw_apply_modes(xc_next, remaining_next, Base.tail(modes), p, desc_name, mode_index + 1)
end

# --- Built-in circuit descriptions ---

"""
    buck_converter_description(; L=2.2e-6, T=1/0.5e6, clock_parameter=false, blanking=0.0)
        -> SwitchingCircuitDescription

Describe the circuit of `buck_converter` for `switching_map`.

The generated map agrees with `buck_converter` up to rounding.

`clock_parameter=true` adds the clock period as a third parameter, which `CycleNoise` can vary. `blanking` is the
time (s) after each clock edge during which the comparator is ignored, so the switch stays closed at least that
long.
"""
function buck_converter_description(; L::Float64=2.2e-6, T::Float64=1/0.5e6, clock_parameter::Bool=false,
                                    blanking::Float64=0.0)
    (L > 0 && T > 0) ||
        throw(ArgumentError("buck_converter_description requires positive L and T; got L=$L, T=$T."))
    0 <= blanking < T || throw(ArgumentError(
        "buck_converter_description: blanking must lie between 0 and the clock period; got $blanking."))
    period = clock_parameter ? (p -> _sw_converter_param(p, 3, T)) : T
    R, C = _BUCK_R, _BUCK_C

    A = SMatrix{2,2}(-1/(R*C), -1/L, 1/C, 0.0)

    b_on = p -> SVector(zero(p[2]), p[2] / L)

    t_on = (x, p) -> _buck_on_time(x, p, L)

    # The switching time assumes a constant output voltage, so the current of the exact flow misses Iref slightly.
    buck_on_boundary = (x_flow, p) -> SVector(x_flow[1], p[1])

    after_blanking = blanking > 0 ? ((x, p) -> _affine_flow_nd(SVector{2}(x), A, b_on(p), blanking)) : ((x, p) -> x)
    on_time = blanking > 0 ? ((x, p) -> blanking + max(t_on(after_blanking(x, p), p), 0.0)) : t_on

    events_on = [
        SwitchingEvent(
            "switch-time-period-border",
            (x, p) -> on_time(x, p) - _sw_period(period, p);
            description="Switching time tn reaches the clock period T; the map changes between switched and unswitched cycles.",
            tolerance=1e-9,
            scale=T
        ),
        SwitchingEvent(
            "switch-time-lower-border",
            (x, p) -> t_on(after_blanking(x, p), p);
            description="The current is already at the reference when the comparator becomes active.",
            tolerance=1e-9,
            scale=T
        )
    ]

    b_off = SVector(0.0, 0.0)

    mode_on  = AffineModeSpec(A, b_on;  duration=t_on, boundary=buck_on_boundary, events=events_on)
    mode_off = AffineModeSpec(A, b_off)
    mode_blanked = AffineModeSpec(A, b_on; duration=(x, p) -> blanking)

    SwitchingCircuitDescription(
        blanking > 0 ? (mode_blanked, mode_on, mode_off) : (mode_on, mode_off), period;
        param_names=clock_parameter ? [:Iref, :Ein, :T] : [:Iref, :Ein],
        default_params=clock_parameter ? [NaN, NaN, T] : [NaN, NaN],
        name="Buck Converter",
        state_dim=2
    )
end

"""
    boost_converter_description(; L=1e-3, C=12e-6, T=100e-6, clock_parameter=false)
        -> SwitchingCircuitDescription

Describe the circuit of `boost_converter` for `switching_map`. The generated map agrees with `boost_converter` up
to rounding.
"""
function boost_converter_description(; L::Float64=1e-3, C::Float64=12e-6, T::Float64=100e-6,
                                     clock_parameter::Bool=false)
    (L > 0 && C > 0 && T > 0) ||
        throw(ArgumentError("boost_converter_description requires positive L, C, T; got L=$L, C=$C, T=$T."))
    period = clock_parameter ? (p -> _sw_converter_param(p, 5, T)) : T

    A_on = p -> begin
        R = length(p) >= 3 ? p[3] : 20.0
        SMatrix{2,2}(-one(R)/(R*C), zero(R), zero(R), zero(R))
    end
    b_on = p -> begin
        E = length(p) >= 2 ? p[2] : 10.0
        SVector(zero(E), E / L)
    end

    t_on = (x, p) -> begin
        E  = length(p) >= 2 ? p[2] : 10.0
        Sc = length(p) >= 4 ? p[4] : 0.0
        denom = E / L + Sc
        denom == 0 && return Inf
        (p[1] - x[2]) / denom
    end

    events_on = [
        SwitchingEvent(
            "on-time-lower-border",
            t_on;
            description="Unclamped switch-on duration reaches zero; the cycle starts at or above the current reference.",
            tolerance=1e-9,
            scale=T
        ),
        SwitchingEvent(
            "on-time-upper-border",
            (x, p) -> _sw_period(period, p) - t_on(x, p);
            description="Unclamped switch-on duration reaches the full clock period; the comparator never trips in the cycle.",
            tolerance=1e-9,
            scale=T
        )
    ]

    A_off = p -> begin
        R = length(p) >= 3 ? p[3] : 20.0
        SMatrix{2,2}(-one(R)/(R*C), -one(R)/L, one(R)/C, zero(R))
    end
    b_off = p -> begin
        E = length(p) >= 2 ? p[2] : 10.0
        SVector(zero(E), E / L)
    end

    mode_on  = AffineModeSpec(A_on, b_on;   duration=t_on, events=events_on)
    mode_off = AffineModeSpec(A_off, b_off)

    SwitchingCircuitDescription(
        (mode_on, mode_off), period;
        param_names=clock_parameter ? [:Iref, :E, :R, :Sc, :T] : [:Iref, :E, :R, :Sc],
        default_params=clock_parameter ? [NaN, 10.0, 20.0, 0.0, T] : [NaN, 10.0, 20.0, 0.0],
        name="Boost (peak-current)",
        state_dim=2
    )
end

function _sw_converter_param(p, idx::Int, default)
    return length(p) >= idx ? p[idx] : default
end

"""
    cuk_converter_description(; Vin=15.0, L1=75e-3, L2=75e-3, rL1=0.02, rL2=0.02, C1=47e-6, C2=47e-6, R=10.0,
                              T=50e-6) -> SwitchingCircuitDescription

Describe a Ćuk converter with peak-current control for `switching_map`.

The state is `[vC2, iL2, vC1, iL1]`: output voltage, output inductor current, voltage of the coupling capacitor
and input inductor current (V, A). The parameters are `[Iref, Vin, R]`: current reference (A), input voltage (V)
and load (Ω). `Vin` and `R` can be left out and then take the values of the keywords. The switch closes at each
clock edge and opens when `iL1 + iL2` reaches `Iref`. Continuous conduction is assumed.

    on:   C2 dvC2/dt = iL2 - vC2/R,    L2 diL2/dt = vC1 - vC2 - rL2 iL2,
          C1 dvC1/dt = -iL2,           L1 diL1/dt = Vin - rL1 iL1
    off:  C2 dvC2/dt = iL2 - vC2/R,    L2 diL2/dt = -vC2 - rL2 iL2,
          C1 dvC1/dt = iL1,            L1 diL1/dt = Vin - vC1 - rL1 iL1

Period 1 loses stability in a period doubling near `Iref = 3.0`, and near 4.0 at `Vin = 20`, the value of the
paper.

# References
- M. B. Debbat, A. El Aroudi, R. Bouyadjra, "Bifurcation Analysis of Current Mode Control Ćuk DC-DC Converter",
  International Journal of Computer Applications 55 (2012), <https://doi.org/10.5120/8735-2810>
"""
function cuk_converter_description(; Vin::Float64=15.0, L1::Float64=75e-3, L2::Float64=75e-3,
                                   rL1::Float64=0.02, rL2::Float64=0.02,
                                   C1::Float64=47e-6, C2::Float64=47e-6,
                                   R::Float64=10.0, T::Float64=50e-6)
    (Vin > 0 && L1 > 0 && L2 > 0 && C1 > 0 && C2 > 0 && R > 0 && T > 0) ||
        throw(ArgumentError("cuk_converter_description requires positive Vin, L1, L2, C1, C2, R, and T."))
    (rL1 >= 0 && rL2 >= 0) ||
        throw(ArgumentError("cuk_converter_description requires non-negative inductor resistances."))

    A_on = p -> begin
        Rp = _sw_converter_param(p, 3, R)
        z = zero(Rp); o = one(Rp)
        SMatrix{4,4}(
            -o/(Rp*C2), -o/L2, z, z,
             o/C2,      -rL2/L2, -o/C1, z,
             z,          o/L2, z, z,
             z,          z, z, -rL1/L1)
    end
    A_off = p -> begin
        Rp = _sw_converter_param(p, 3, R)
        z = zero(Rp); o = one(Rp)
        SMatrix{4,4}(
            -o/(Rp*C2), -o/L2, z, z,
             o/C2,      -rL2/L2, z, z,
             z,          z, z, -o/L1,
             z,          z, o/C1, -rL1/L1)
    end
    b = p -> begin
        Vinp = _sw_converter_param(p, 2, Vin)
        SVector(zero(Vinp), zero(Vinp), zero(Vinp), Vinp / L1)
    end
    t_on = (x, p) -> _sw_peak_current_on_time(x, p, A_on, b, T, 1, (2, 4), 72)

    events_on = [
        SwitchingEvent(
            "sum-current-lower-border",
            (x, p) -> x[2] + x[4] - p[1];
            description="The clock-edge sum current is already at or above the reference, so the ON interval collapses.",
            tolerance=1e-8,
            scale=1.0
        ),
        SwitchingEvent(
            "sum-current-upper-border",
            (x, p) -> p[1] - (begin
                A = SMatrix{4,4}(_sw_A(A_on, p))
                bv = SVector{4}(_sw_b(b, p))
                y = _affine_flow_nd(SVector{4}(x), A, bv, T)
                y[2] + y[4]
            end);
            description="The sum current reaches the reference at the end of the clock period; beyond this border the cycle is all-ON.",
            tolerance=1e-8,
            scale=1.0
        )
    ]

    mode_on = AffineModeSpec(A_on, b; duration=t_on, events=events_on)
    mode_off = AffineModeSpec(A_off, b)
    SwitchingCircuitDescription(
        (mode_on, mode_off), T;
        param_names=[:Iref, :Vin, :R],
        default_params=[NaN, Vin, R],
        name="Cuk (peak-current)",
        state_dim=4
    )
end

"""
    sepic_converter_description(; Vin=24.0, L1=17.8e-6, L2=37e-6, rL1=0.13, rL2=0.019, C1=0.4e-6, C2=47e-6, R=10.0,
                                T=2e-6) -> SwitchingCircuitDescription

Describe a SEPIC converter with peak-current control for `switching_map`.

State, parameters and switching rule are those of `cuk_converter_description`.

    on:   C2 dvC2/dt = -vC2/R,                L2 diL2/dt = vC1 - rL2 iL2,
          C1 dvC1/dt = -iL2,                  L1 diL1/dt = Vin - rL1 iL1
    off:  C2 dvC2/dt = iL1 + iL2 - vC2/R,     L2 diL2/dt = -vC2 - rL2 iL2,
          C1 dvC1/dt = iL1,                   L1 diL1/dt = Vin - vC1 - vC2 - rL1 iL1

Period 1 loses stability in a period doubling near `Iref = 5.25`.

# References
- M. B. Debbat, A. El Aroudi, R. Giral, L. Martinez-Salamero, "Stability analysis and bifurcations of SEPIC
  DC-DC converter using a discrete-time model", IEEE International Conference on Industrial Technology (2002),
  <https://doi.org/10.1109/ICIT.2002.1189317>
"""
function sepic_converter_description(; Vin::Float64=24.0, L1::Float64=17.8e-6, L2::Float64=37e-6,
                                     rL1::Float64=0.13, rL2::Float64=0.019,
                                     C1::Float64=0.4e-6, C2::Float64=47e-6,
                                     R::Float64=10.0, T::Float64=2e-6)
    (Vin > 0 && L1 > 0 && L2 > 0 && C1 > 0 && C2 > 0 && R > 0 && T > 0) ||
        throw(ArgumentError("sepic_converter_description requires positive Vin, L1, L2, C1, C2, R, and T."))
    (rL1 >= 0 && rL2 >= 0) ||
        throw(ArgumentError("sepic_converter_description requires non-negative inductor resistances."))

    A_on = p -> begin
        Rp = _sw_converter_param(p, 3, R)
        z = zero(Rp); o = one(Rp)
        SMatrix{4,4}(
            -o/(Rp*C2), z, z, z,
             z,        -rL2/L2, -o/C1, z,
             z,         o/L2, z, z,
             z,         z, z, -rL1/L1)
    end
    A_off = p -> begin
        Rp = _sw_converter_param(p, 3, R)
        z = zero(Rp); o = one(Rp)
        SMatrix{4,4}(
            -o/(Rp*C2), -o/L2, z, -o/L1,
             o/C2,      -rL2/L2, z, z,
             z,          z, z, -o/L1,
             o/C2,       z, o/C1, -rL1/L1)
    end
    b = p -> begin
        Vinp = _sw_converter_param(p, 2, Vin)
        SVector(zero(Vinp), zero(Vinp), zero(Vinp), Vinp / L1)
    end
    t_on = (x, p) -> _sw_peak_current_on_time(x, p, A_on, b, T, 1, (2, 4), 72)

    events_on = [
        SwitchingEvent(
            "sum-current-lower-border",
            (x, p) -> x[2] + x[4] - p[1];
            description="The clock-edge sum current is already at or above the reference, so the ON interval collapses.",
            tolerance=1e-8,
            scale=1.0
        ),
        SwitchingEvent(
            "sum-current-upper-border",
            (x, p) -> p[1] - (begin
                A = SMatrix{4,4}(_sw_A(A_on, p))
                bv = SVector{4}(_sw_b(b, p))
                y = _affine_flow_nd(SVector{4}(x), A, bv, T)
                y[2] + y[4]
            end);
            description="The sum current reaches the reference at the end of the clock period; beyond this border the cycle is all-ON.",
            tolerance=1e-8,
            scale=1.0
        )
    ]

    mode_on = AffineModeSpec(A_on, b; duration=t_on, events=events_on)
    mode_off = AffineModeSpec(A_off, b)
    SwitchingCircuitDescription(
        (mode_on, mode_off), T;
        param_names=[:Iref, :Vin, :R],
        default_params=[NaN, Vin, R],
        name="SEPIC (peak-current)",
        state_dim=4
    )
end

"""
    cuk_converter(; kwargs...) -> DiscreteMap

Create the stroboscopic map of the Ćuk converter described at `cuk_converter_description`, which also lists the
keywords.
"""
function cuk_converter(; kwargs...)
    switching_map(cuk_converter_description(; kwargs...))
end

"""
    sepic_converter(; kwargs...) -> DiscreteMap

Create the stroboscopic map of the SEPIC converter described at `sepic_converter_description`, which also lists the
keywords.
"""
function sepic_converter(; kwargs...)
    switching_map(sepic_converter_description(; kwargs...))
end
