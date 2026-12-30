const _BUCK_R = 1.6        # Ω
const _BUCK_C = 39.1e-6    # F

# Time until the comparator opens the switch, for a constant output voltage. Negative if the current starts above the
# reference, so that the switch does not close, and Inf if the output voltage keeps the current from rising.
function _buck_on_time(x, p, L)
    V, I = x[1], x[2]
    Iref, Ein = p[1], p[2]
    I >= Iref && return L * (Iref - I) / Ein    # only the sign matters
    tn = L * (Iref - I) / (Ein - V)
    return V < Ein ? tn : oftype(tn, Inf)
end

function _buck_rule(x, p; L=2.2e-6, T=1/0.5e6)
    Vn, In = x[1], x[2]
    Iref, Ein = p[1], p[2]
    R, C = _BUCK_R, _BUCK_C
    on_time = _buck_on_time(x, p, L)

    a = -1 / (2 * R * C)
    b = sqrt(1 / (L * C) - 1 / (4 * R^2 * C^2))
    c3 = Vn - Ein
    c4 = (a / b) * (Vn + Ein) + In / (b * C)

    if on_time >= T
        c1 = In - Ein / R
        c2 = (1 / b) * ((Ein - Vn) / L - a * (In - Ein / R))
        In_next = exp(a * T) * (c1 * cos(b * T) + c2 * sin(b * T)) + Ein / R
        Vn_next = exp(a * T) * (c3 * cos(b * T) + c4 * sin(b * T)) + Ein
    else
        tn, k1 = on_time > 0 ? (on_time, Iref) : (zero(on_time), In)
        Vc0 = exp(a * tn) * (c3 * cos(b * tn) + c4 * sin(b * tn)) + Ein
        k2 = (-1 / (b * L)) * (Vc0 + a * L * k1)
        off = T - tn
        In_next = exp(a * off) * (k1 * cos(b * off) + k2 * sin(b * off))
        Vn_next = -L * exp(a * off) * ((k1 * a + k2 * b) * cos(b * off) + (k2 * a - k1 * b) * sin(b * off))
    end

    SVector(Vn_next, In_next)
end

"""
    buck_converter(; L=2.2e-6, T=1/0.5e6) -> DiscreteMap

Create the stroboscopic map of a buck converter with peak-current control, sampled once per clock period `T`.

The state is `[V, I]`: output voltage (V) and inductor current (A). The parameters are `[Iref, Ein]`: current
reference (A) and input voltage (V). The load `R = 1.6 Ω` and the capacitor `C = 39.1 µF` are fixed.

    on:   dV/dt = I/C - V/(RC),    dI/dt = (Ein - V)/L
    off:  dV/dt = I/C - V/(RC),    dI/dt = -V/L
    t_on = L (Iref - I)/(Ein - V)

The formula for `t_on` treats the output voltage as constant while the switch is closed, and the current is
then set to `Iref`. The switch stays open for the whole period if the period starts with `I >= Iref`. Otherwise it stays
closed for the whole period if `t_on >= T` or `V >= Ein`. Because the current is set to `Iref`, the map jumps at
`t_on = T`, so a border collision there is `:noncontinuous`. The switching events are the borders `t_on = T` and
`t_on = 0`.

The filter must be underdamped, `L < 4R²C`; `buck_converter_description` has no such limit.

At `Ein = 5` period 2 appears near `Iref = 2.1` and chaos near 2.7.

# References
- C.-Y. Chang, X. Zhao, F. Yang, C.-E. Wu, "Bifurcation and chaos in high-frequency peak current mode Buck
  converter", Chinese Physics B 25 (2016), <https://doi.org/10.1088/1674-1056/25/7/070504>. The component
  values used here are not from this paper.
"""
function buck_converter(; L::Float64=2.2e-6, T::Float64=1/0.5e6)
    (L > 0 && T > 0) ||
        throw(ArgumentError("buck_converter requires positive circuit constants: L=$L, T=$T."))
    L < 4 * _BUCK_R^2 * _BUCK_C || throw(ArgumentError(
        "buck_converter requires an underdamped filter, L < 4R²C = $(4 * _BUCK_R^2 * _BUCK_C); got L=$L."))
    f = (x, p) -> _buck_rule(x, p; L=L, T=T)
    events = [
        SwitchingEvent(
            "switch-time-period-border",
            (x, p) -> _buck_on_time(x, p, L) - T;
            description="Switching time tn reaches the clock period T; the map changes between switched and unswitched cycles.",
            tolerance=1e-9,
            scale=T
        ),
        SwitchingEvent(
            "switch-time-lower-border",
            (x, p) -> _buck_on_time(x, p, L);
            description="The current is already at the reference at the clock edge.",
            tolerance=1e-9,
            scale=T
        )
    ]
    DiscreteMap(f, 2, [:Iref, :Ein], "Buck Converter"; switching_events=events)
end
