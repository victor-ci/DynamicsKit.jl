# Exact exp(A τ) (x - x_eq) + x_eq for the LC circuit of the OFF stage, A = [-1/(RC) 1/C; -1/L 0].
# psi0 is cos, cosh or 1 and psi1 is sin/ω, sinh/s or τ (under-, over- and critically damped). A small band
# around critical damping uses the limit, which avoids dividing by a vanishing ω or s.
function _boost_off_flow(v, i, tau, veq, ieq, R, L, C)
    w1 = v - veq
    w2 = i - ieq
    a = -1 / (2 * R * C)
    Aw1 = -w1 / (R * C) + w2 / C
    Aw2 = -w1 / L
    omega_sq = 1 / (L * C)
    disc = a * a - omega_sq          # >0 overdamped, <0 underdamped, ~=0 critical
    e = exp(a * tau)
    if disc < -1e-10 * omega_sq
        omega = sqrt(-disc)
        psi0 = cos(omega * tau)
        psi1 = sin(omega * tau) / omega
    elseif disc > 1e-10 * omega_sq
        s = sqrt(disc)
        psi0 = cosh(s * tau)
        psi1 = sinh(s * tau) / s
    else
        psi0 = one(tau)
        psi1 = tau
    end
    nv = e * (psi0 * w1 + psi1 * (Aw1 - a * w1)) + veq
    ni = e * (psi0 * w2 + psi1 * (Aw2 - a * w2)) + ieq
    return nv, ni
end

function _boost_pcm_rule(x, p; L=1e-3, C=12e-6, T=100e-6)
    V, I = x[1], x[2]
    Iref = p[1]
    E    = length(p) >= 2 ? p[2] : 10.0
    R    = length(p) >= 3 ? p[3] : 20.0
    Sc   = length(p) >= 4 ? p[4] : 0.0

    t_on = clamp((Iref - I) / (E / L + Sc), 0.0, T)

    V1 = V * exp(-t_on / (R * C))
    I1 = I + (E / L) * t_on

    V2, I2 = _boost_off_flow(V1, I1, T - t_on, E, E / R, R, L, C)
    return SVector(V2, I2)
end

function _boost_raw_on_time(x, p; L=1e-3)
    I = x[2]
    Iref = p[1]
    E = length(p) >= 2 ? p[2] : 10.0
    Sc = length(p) >= 4 ? p[4] : 0.0
    denom = E / L + Sc
    denom == 0 && return Inf
    return (Iref - I) / denom
end

"""
    boost_converter(; L=1e-3, C=12e-6, T=100e-6, clock_parameter=false) -> DiscreteMap

Create the stroboscopic map of a boost converter with peak-current control, sampled once per clock period `T`.

The state is `[V, I]`: output voltage (V) and inductor current (A). The parameters are `[Iref, E, R, Sc]`:
current reference (A), input voltage (V), load (Ω) and slope compensation (A/s). Parameters left out take
`E = 10`, `R = 20` and `Sc = 0`.

    on:   dV/dt = -V/(RC),         dI/dt = E/L
    off:  dV/dt = I/C - V/(RC),    dI/dt = (E - V)/L
    t_on = clamp((Iref - I)/(E/L + Sc), 0, T)

Continuous conduction is assumed: the diode is not modelled, so `I` can become negative at small `Iref`.
At the default values period 2 appears near `Iref = 1.7`, chaos near 2.7 and a period-3 window near 4.8.

`clock_parameter=true` adds the clock period as a fifth parameter, which `CycleNoise` can vary.

# References
- W. C. Y. Chan, C. K. Tse, "Study of bifurcations in current-programmed DC/DC boost converters: from
  quasiperiodicity to period-doubling", IEEE Trans. Circuits Syst. I 44 (1997),
  <https://doi.org/10.1109/81.645154>
"""
function boost_converter(; L::Float64=1e-3, C::Float64=12e-6, T::Float64=100e-6, clock_parameter::Bool=false)
    (L > 0 && C > 0 && T > 0) ||
        throw(ArgumentError("boost_converter requires positive circuit constants: L=$L, C=$C, T=$T."))
    period = clock_parameter ? (p -> _sw_converter_param(p, 5, T)) : (p -> T)
    f = (x, p) -> _boost_pcm_rule(x, p; L=L, C=C, T=period(p))
    events = [
        SwitchingEvent(
            "on-time-lower-border",
            (x, p) -> _boost_raw_on_time(x, p; L=L);
            description="Unclamped switch-on duration reaches zero; the cycle starts at or above the current reference.",
            tolerance=1e-9,
            scale=T
        ),
        SwitchingEvent(
            "on-time-upper-border",
            (x, p) -> period(p) - _boost_raw_on_time(x, p; L=L);
            description="Unclamped switch-on duration reaches the full clock period; the comparator never trips in the cycle.",
            tolerance=1e-9,
            scale=T
        )
    ]
    param_names = clock_parameter ? [:Iref, :E, :R, :Sc, :T] : [:Iref, :E, :R, :Sc]
    default_params = clock_parameter ? [NaN, 10.0, 20.0, 0.0, T] : [NaN, 10.0, 20.0, 0.0]
    DiscreteMap(f, 2, param_names, "Boost (peak-current)"; switching_events=events, default_params=default_params)
end
