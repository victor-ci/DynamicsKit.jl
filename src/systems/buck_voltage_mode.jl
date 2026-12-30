# Exact exp(A τ) (x - x_eq) + x_eq for the LC filter, A = [-1/(RC) 1/C; -1/L 0]. `_boost_off_flow` explains
# psi0, psi1 and the band around critical damping.
function _buck_vm_flow(v, i, tau, veq, ieq, R, L, C)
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

function _buck_voltage_mode_rule(x, p; L=20e-3, C=47e-6, T=400e-6, VL=3.8, VU=8.2)
    v, i = x[1], x[2]
    E    = p[1]
    Vref = length(p) >= 2 ? p[2] : 11.3
    R    = length(p) >= 3 ? p[3] : 22.0
    gain = length(p) >= 4 ? p[4] : 1.2

    d = (gain * (Vref - v) - VL) / (VU - VL)
    d = clamp(d, 0.0, 1.0)

    v1, i1 = _buck_vm_flow(v, i, d * T, E, E / R, R, L, C)
    v2, i2 = _buck_vm_flow(v1, i1, (1 - d) * T, 0.0, 0.0, R, L, C)
    return SVector(v2, i2)
end

function _buck_voltage_mode_raw_duty(x, p; VL=3.8, VU=8.2)
    v = x[1]
    Vref = length(p) >= 2 ? p[2] : 11.3
    gain = length(p) >= 4 ? p[4] : 1.2
    return (gain * (Vref - v) - VL) / (VU - VL)
end

"""
    buck_voltage_mode(; L=20e-3, C=47e-6, T=400e-6, VL=3.8, VU=8.2) -> DiscreteMap

Create the stroboscopic map of a buck converter with voltage-mode PWM control, sampled once per clock period
`T`.

The state is `[v, i]`: output voltage (V) and inductor current (A). The parameters are `[E, Vref, R, gain]`:
input voltage (V), reference voltage (V), load (Ω) and gain of the error amplifier. Parameters left out take
`Vref = 11.3`, `R = 22` and `gain = 1.2`.

    on:   dv/dt = i/C - v/(RC),    di/dt = (E - v)/L
    off:  dv/dt = i/C - v/(RC),    di/dt = -v/L
    d = clamp((gain (Vref - v) - VL)/(VU - VL), 0, 1)

The duty cycle `d` is fixed by the voltage at the start of the period (regular sampling); the PWM ramp runs
from `VL` to `VU` (V).

At the default values period 1 loses stability in a Neimark-Sacker bifurcation near `gain = 1.5` (1.49 at
`E = 20`, 1.46 at `E = 30`). Quasiperiodic, mode-locked and chaotic orbits follow at larger gains.

# References
- J. H. B. Deane, D. C. Hamill, "Analysis, simulation and experimental study of chaos in the buck converter",
  IEEE Power Electronics Specialists Conference (1990), <https://doi.org/10.1109/PESC.1990.131228>. The circuit
  values are from this paper, which uses natural sampling.
"""
function buck_voltage_mode(; L::Float64=20e-3, C::Float64=47e-6, T::Float64=400e-6,
                           VL::Float64=3.8, VU::Float64=8.2)
    f = (x, p) -> _buck_voltage_mode_rule(x, p; L=L, C=C, T=T, VL=VL, VU=VU)
    events = [
        SwitchingEvent(
            "duty-lower-border",
            (x, p) -> _buck_voltage_mode_raw_duty(x, p; VL=VL, VU=VU);
            description="Unclamped PWM duty cycle reaches the lower rail d=0.",
            tolerance=1e-6,
            scale=1.0
        ),
        SwitchingEvent(
            "duty-upper-border",
            (x, p) -> 1.0 - _buck_voltage_mode_raw_duty(x, p; VL=VL, VU=VU);
            description="Unclamped PWM duty cycle reaches the upper rail d=1.",
            tolerance=1e-6,
            scale=1.0
        )
    ]
    DiscreteMap(f, 2, [:E, :Vref, :R, :gain], "Buck (voltage-mode)"; switching_events=events,
                default_params=[NaN, 11.3, 22.0, 1.2])
end
