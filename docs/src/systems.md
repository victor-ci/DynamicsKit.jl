# Built-in systems

These systems are ready to use. Follow a link to see the equations, units and references of a system. To add a system of
your own, see [Your own system](your-own-system.md).

## Maps

| System | Parameters | Where to look |
| :--- | :--- | :--- |
| [`henon_map`](@ref) | `a`, `b` | period doublings from ``a = 0.37``, chaos from about 1.06 |
| [`ikeda_map`](@ref) | `u`, `a`, `b` | chaos next to a stable fixed point at ``u = 0.9`` |

## Switching converters

These are maps from one clock period to the next. Their states are voltages in V and currents in A.

| System | Parameters | Where to look |
| :--- | :--- | :--- |
| [`boost_converter`](@ref) | `Iref`, `E`, `R`, `Sc` | period doubling near 1.7 A, chaos from about 2.7 A, period 3 near 4.8 A |
| [`buck_converter`](@ref) | `Iref`, `Ein` | with a 5 V input: period 2 near 2.1 A, chaos near 2.7 A |
| [`buck_voltage_mode`](@ref) | `E`, `Vref`, `R`, `gain` | quasiperiodic motion from a gain of about 1.5 |
| [`cuk_converter`](@ref) | `Iref`, `Vin`, `R` | with a 15 V input: first period doubling near 3.0 A |
| [`sepic_converter`](@ref) | `Iref`, `Vin`, `R` | first period doubling near 5.25 A |

[`switching_map`](@ref) builds such a map from the circuit equations of each switch state.

## Oscillators

| System | Parameters | Where to look |
| :--- | :--- | :--- |
| [`rossler_oscillator`](@ref) | `a`, `b`, `c` | period doublings along `c`, chaos from about 4.2 |
| [`vilnius_oscillator`](@ref) | `a`, `b`, `epsilon` | chaos from about ``a = 0.22``, with periodic windows |
| [`memristive_diode_bridge`](@ref) | `a`, `c`, `k` | several attractors at the same parameters |
| [`colpitts_simple_oscillator`](@ref) | `C1`, `C2`, `beta`, `V1`, `V2` | chaos at the default values |
| [`colpitts_exponential_oscillator`](@ref) | as above | transistor with an exponential characteristic |
| [`colpitts_dynamic_beta_oscillator`](@ref) | `C1`, `C2`, `V1`, `V2` | current gain that depends on the current |

The memristive diode bridge is stiff: some of its variables change much faster than others. Use a [solver for stiff
equations](performance.md#Choose-a-solver) for it.

## Parameters that you leave out

`sys.default_params` holds the default values, and `NaN` marks a parameter that has no default, usually the one that you
sweep:

```@example systems
using DynamicsKit

sys = boost_converter()
println(sys.param_names)
println(sys.default_params)
```

Give a value for every `NaN` parameter that you do not sweep. Most analyses stop with an error if one is missing.
