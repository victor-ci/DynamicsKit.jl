# [Systems](@id api-systems)

## Describing a system

```@docs
DynamicalSystem
DiscreteMap
ContinuousODE
PoincareSection
SwitchingEvent
state_dim
switching_events
```

## Solvers and conversion

```@docs
select_ode_solver
to_dynamicalsystem
```

## Switching circuits

```@docs
switching_map
SwitchingCircuitDescription
AffineModeSpec
buck_converter_description
boost_converter_description
cuk_converter_description
sepic_converter_description
```

## Built-in maps and oscillators

```@docs
henon_map
ikeda_map
rossler_oscillator
vilnius_oscillator
colpitts_simple_oscillator
colpitts_exponential_oscillator
colpitts_dynamic_beta_oscillator
memristive_diode_bridge
```

## Built-in converters

```@docs
buck_converter
buck_voltage_mode
boost_converter
cuk_converter
sepic_converter
```
