function _colpitts_section()
    PoincareSection(
        (u, t, integrator) -> u[3];
        direction = :up,
        projection = [1, 2],
        template = [0.0, 0.0, 0.0],
        constant_normal = [0.0, 0.0, 1.0]
    )
end

# The exponent is clamped, so that a trial step of the solver cannot overflow.
function _colpitts_collector_current(vbe::Float64, IS::Float64, VT::Float64)
    return max(IS * expm1(clamp(vbe / VT, -50.0, 50.0)), 0.0)
end

# Current gain fitted to the datasheet curve of the 2N3904.
function _colpitts_dynamic_beta(ic::Float64, a::Float64, b::Float64, c::Float64)
    scaled = ic / b
    return a * scaled / (1 + scaled + (ic / c)^2)
end

function _colpitts_core!(du, u, C1, C2, R1, RL, V1, V2, L1, V3, ib, ic)
    vc1, vc2, iL = u
    du[1] = (iL - ic) / C1
    du[2] = ((-V1 + V3 - vc2) / R1 + iL + ib) / C2
    du[3] = (V2 - vc1 + V3 - vc2 - iL * RL) / L1
    nothing
end

# Out-of-place form for the GPU, which needs an `SVector` right-hand side.
@inline function _colpitts_core_svector(u::SVector{S, T}, C1, C2, R1, RL, V1, V2, L1, V3, ib, ic) where {S, T}
    vc1 = u[1]; vc2 = u[2]; iL = u[3]
    return SVector{S, T}(
        (iL - ic) / C1,
        ((-V1 + V3 - vc2) / R1 + iL + ib) / C2,
        (V2 - vc1 + V3 - vc2 - iL * RL) / L1,
    )
end

"""
    colpitts_simple_oscillator(; C1=40e-9, C2=40e-9, beta=265.0, R1=425.0, RL=33.0, V1=5.0, V2=5.0, L1=80e-6,
                               RON=400.0, VTH=0.75, V3=0.0, tspan_hint=0.02) -> ContinuousODE

Create a Colpitts oscillator with a piecewise-linear transistor model.

The state is `[V_C1, V_C2, I_L]`: two capacitor voltages (V) and the inductor current (A). The parameters are
`[C1, C2, beta, V1, V2]`: capacitances (F), current gain and supply voltages (V).

    C1 dV_C1/dt = I_L - i_C
    C2 dV_C2/dt = (V3 - V1 - V_C2)/R1 + I_L + i_B
    L1 dI_L/dt  = V2 + V3 - V_C1 - V_C2 - RL I_L
    i_B = max(v_BE - VTH, 0)/RON,    i_C = beta i_B,    v_BE = V3 - V_C2

The section is `I_L = 0` with upward crossings and keeps `(V_C1, V_C2)`. The default values give chaos;
smaller `C1 = C2` lead to period 2 (20 nF) and period 1 (5 nF).

# References
- M. P. Kennedy, "Chaos in the Colpitts oscillator", IEEE Trans. Circuits Syst. I 41 (1994),
  <https://doi.org/10.1109/81.331536>
"""
function colpitts_simple_oscillator(;
    C1::Float64 = 40e-9,
    C2::Float64 = 40e-9,
    beta::Float64 = 265.0,
    R1::Float64 = 425.0,
    RL::Float64 = 33.0,
    V1::Float64 = 5.0,
    V2::Float64 = 5.0,
    L1::Float64 = 80e-6,
    RON::Float64 = 400.0,
    VTH::Float64 = 0.75,
    V3::Float64 = 0.0,
    tspan_hint::Float64 = 0.02
)
    f! = function(du, u, p, t)
        C1p = p[1]
        C2p = p[2]
        betap = max(p[3], eps(Float64))
        V1p = p[4]
        V2p = p[5]

        vbe = V3 - u[2]
        ib = vbe <= VTH ? 0.0 : (vbe - VTH) / RON
        ic = betap * ib
        _colpitts_core!(du, u, C1p, C2p, R1, RL, V1p, V2p, L1, V3, ib, ic)
    end

    f_oop = function(u::SVector{Sv, Tv}, p, t) where {Sv, Tv}
        C1p = p[1]; C2p = p[2]
        betap = max(p[3], eps(Float64))
        V1p = p[4]; V2p = p[5]
        vbe = V3 - u[2]
        ib = vbe <= VTH ? 0.0 : (vbe - VTH) / RON
        ic = betap * ib
        return _colpitts_core_svector(u, C1p, C2p, R1, RL, V1p, V2p, L1, V3, ib, ic)
    end

    ContinuousODE(
        f!, 3, _colpitts_section(), [:C1, :C2, :beta, :V1, :V2], "Colpitts (simple)";
        tspan_hint = tspan_hint,
        default_initial_state = [0.0, 0.0, 0.0],
        default_params = [C1, C2, beta, V1, V2],
        f_svector = f_oop
    )
end

"""
    colpitts_exponential_oscillator(; IS=1e-15, VT=26e-3, kwargs...) -> ContinuousODE

Create a Colpitts oscillator with an exponential transistor model.

State, parameters, section, equations and the other keywords are those of `colpitts_simple_oscillator`, except
for the transistor currents, with the saturation current `IS` (A) and the thermal voltage `VT` (V):

    i_C = max(IS (exp(v_BE/VT) - 1), 0),    i_B = i_C/beta
"""
function colpitts_exponential_oscillator(;
    C1::Float64 = 40e-9,
    C2::Float64 = 40e-9,
    beta::Float64 = 265.0,
    R1::Float64 = 425.0,
    RL::Float64 = 33.0,
    V1::Float64 = 5.0,
    V2::Float64 = 5.0,
    L1::Float64 = 80e-6,
    IS::Float64 = 1e-15,
    VT::Float64 = 26e-3,
    V3::Float64 = 0.0,
    tspan_hint::Float64 = 0.02
)
    f! = function(du, u, p, t)
        C1p = p[1]
        C2p = p[2]
        betap = max(p[3], eps(Float64))
        V1p = p[4]
        V2p = p[5]

        vbe = V3 - u[2]
        ic = _colpitts_collector_current(vbe, IS, VT)
        ib = ic / betap
        _colpitts_core!(du, u, C1p, C2p, R1, RL, V1p, V2p, L1, V3, ib, ic)
    end

    f_oop = function(u::SVector{Sv, Tv}, p, t) where {Sv, Tv}
        C1p = p[1]; C2p = p[2]
        betap = max(p[3], eps(Float64))
        V1p = p[4]; V2p = p[5]
        vbe = V3 - u[2]
        ic = _colpitts_collector_current(vbe, IS, VT)
        ib = ic / betap
        return _colpitts_core_svector(u, C1p, C2p, R1, RL, V1p, V2p, L1, V3, ib, ic)
    end

    ContinuousODE(
        f!, 3, _colpitts_section(), [:C1, :C2, :beta, :V1, :V2], "Colpitts (exponential)";
        tspan_hint = tspan_hint,
        default_initial_state = [0.0, 0.0, 0.0],
        default_params = [C1, C2, beta, V1, V2],
        f_svector = f_oop
    )
end

"""
    colpitts_dynamic_beta_oscillator(; beta_a=328.82, beta_b=0.00025, beta_c=0.0034, beta_floor=1e-3, kwargs...)
        -> ContinuousODE

Create a Colpitts oscillator with an exponential transistor model whose current gain depends on the collector
current, fitted to the datasheet curve of the 2N3904.

It differs from `colpitts_exponential_oscillator` in the gain, which is not below `beta_floor`, and in the
parameters, which are `[C1, C2, V1, V2]`:

    beta = beta_a s/(1 + s + (i_C/beta_c)²),    s = i_C/beta_b    (beta_b and beta_c in A)
"""
function colpitts_dynamic_beta_oscillator(;
    C1::Float64 = 40e-9,
    C2::Float64 = 40e-9,
    R1::Float64 = 425.0,
    RL::Float64 = 33.0,
    V1::Float64 = 5.0,
    V2::Float64 = 5.0,
    L1::Float64 = 80e-6,
    IS::Float64 = 1e-15,
    VT::Float64 = 26e-3,
    V3::Float64 = 0.0,
    beta_a::Float64 = 328.82,
    beta_b::Float64 = 0.00025,
    beta_c::Float64 = 0.0034,
    beta_floor::Float64 = 1e-3,
    tspan_hint::Float64 = 0.02
)
    f! = function(du, u, p, t)
        C1p = p[1]
        C2p = p[2]
        V1p = p[3]
        V2p = p[4]

        vbe = V3 - u[2]
        ic = _colpitts_collector_current(vbe, IS, VT)
        beta_dyn = ic <= 0 ? 0.0 : max(beta_floor, _colpitts_dynamic_beta(ic, beta_a, beta_b, beta_c))
        ib = ic <= 0 ? 0.0 : ic / beta_dyn
        _colpitts_core!(du, u, C1p, C2p, R1, RL, V1p, V2p, L1, V3, ib, ic)
    end

    f_oop = function(u::SVector{Sv, Tv}, p, t) where {Sv, Tv}
        C1p = p[1]; C2p = p[2]
        V1p = p[3]; V2p = p[4]
        vbe = V3 - u[2]
        ic = _colpitts_collector_current(vbe, IS, VT)
        beta_dyn = ic <= 0 ? 0.0 : max(beta_floor, _colpitts_dynamic_beta(ic, beta_a, beta_b, beta_c))
        ib = ic <= 0 ? 0.0 : ic / beta_dyn
        return _colpitts_core_svector(u, C1p, C2p, R1, RL, V1p, V2p, L1, V3, ib, ic)
    end

    ContinuousODE(
        f!, 3, _colpitts_section(), [:C1, :C2, :V1, :V2], "Colpitts (dynamic beta)";
        tspan_hint = tspan_hint,
        default_initial_state = [0.0, 0.0, 0.0],
        default_params = [C1, C2, V1, V2],
        f_svector = f_oop
    )
end
