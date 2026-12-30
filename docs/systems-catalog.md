# Built-in systems catalog

> The [documentation site](https://victor-ci.github.io/DynamicsKit.jl/dev/) is replacing this guide. Where the two
> differ, the reference on the site is correct.

The package exports built-in constructors for discrete maps and continuous ODE systems. The
[DynamicsKitWorkbench.jl](https://github.com/victor-ci/DynamicsKitWorkbench.jl) package exposes the same systems with documented parameters, defaults, and
presets; the analyses listed below are library capabilities available to any caller.

## System table

| Key | Constructor | Kind | Parameters | Analyses |
| --- | --- | --- | --- | --- |
| `henon` | `henon_map()` | Discrete map | `a`, `b` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, basins, 2D map |
| `buck` | `buck_converter()` | Discrete switching map | `Iref`, `Ein` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, basins, 2D map |
| `buck_voltage_mode` | `buck_voltage_mode(...)` | Discrete switching map | `E`, `Vref`, `R`, `gain` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, basins, 2D map |
| `boost_converter` | `boost_converter(...)` | Discrete switching map | `Iref`, `E`, `R`, `Sc` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, 2D map |
| `cuk_converter` | `cuk_converter(...)` | Discrete switching map | `Iref`, `Vin`, `R` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, 2D map |
| `sepic_converter` | `sepic_converter(...)` | Discrete switching map | `Iref`, `Vin`, `R` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, 2D map |
| `vilnius` | `vilnius_oscillator(...)` | Continuous ODE | `a`, `b`, `epsilon` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, phase portrait, Power spectrum, skeleton, 2D map |
| `colpitts_simple` | `colpitts_simple_oscillator(...)` | Continuous ODE | `C1`, `C2`, `beta`, `V1`, `V2` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, phase portrait, Power spectrum, skeleton, 2D map |
| `colpitts_exponential` | `colpitts_exponential_oscillator(...)` | Continuous ODE | `C1`, `C2`, `beta`, `V1`, `V2` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, phase portrait, Power spectrum, skeleton, 2D map |
| `colpitts_dynamic_beta` | `colpitts_dynamic_beta_oscillator(...)` | Continuous ODE | `C1`, `C2`, `V1`, `V2` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, phase portrait, Power spectrum, skeleton, 2D map |
| `ikeda` | `ikeda_map(...)` | Discrete map | `u`, `a`, `b` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, skeleton, basins, 2D map |
| `rossler` | `rossler_oscillator(...)` | Continuous ODE | `a`, `b`, `c` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, phase portrait, Power spectrum, skeleton, 2D map |
| `memristive_diode_bridge` | `memristive_diode_bridge(...)` | Continuous ODE | `a`, `c`, `k` | atlas, continuation, brute force, Lyapunov diagram, Codim-2 curves, phase portrait, Power spectrum, skeleton, basins, 2D map |

Here "2D map" means the two-parameter operating-map analysis, not the state dimension.

## Henon map

Classic dissipative quadratic map. The primary sweep is usually `a`, with `b` controlling dissipation.

Typical uses:

- period-doubling cascade;
- hidden finite-period windows;
- atlas window detection and branch recovery;
- fixed-seed 2D `(a, b)` period maps;
- codim-2 overlays on the `(a, b)` plane.

## Buck converter

Piecewise-smooth switching map for a DC-DC buck converter. Parameters include reference current and input voltage. Switching-event diagnostics help identify guard proximity.

Typical uses:

- switching-map period classification;
- border-collision diagnostics;
- basins in state space;
- 2D current/voltage maps.

## Voltage-mode buck converter

Regular-sampled voltage-mode PWM buck converter with a closed-form map. The default gain sweep shows a Neimark-Sacker-like torus birth near the gain range where complex multipliers cross the unit circle. Duty clamp proximity is reported through switching-event guards.

Typical uses:

- gain continuation and multiplier diagnostics;
- quasiperiodic/neutral Lyapunov map regions;
- duty-saturation guard interpretation.

## Peak-current boost converter

Peak-current-mode PWM boost converter with a closed-form map. Sweeping `Iref` shows the classic current-mode subharmonic period-doubling cascade; slope compensation `Sc` stabilizes the period-1 region.

Typical uses:

- subharmonic instability studies;
- `(Iref, Sc)` stabilization maps;
- switching-event diagnostics.

Basin analysis is rarely useful for this model; the default workflow focuses on the monostable cascade.

`boost_converter(clock_parameter=true)` adds the clock period `T` as a fifth parameter, which `CycleNoise` needs for clock jitter.

A description-based equivalent that produces the same `DiscreteMap` is available via
`switching_map(boost_converter_description())` (see the switching-map generator below).

## Fourth-order Cuk and SEPIC converters

`cuk_converter()` and `sepic_converter()` are generated four-state current-programmed
switching maps with state order `[vC2, iL2, vC1, iL1]`. Both use a clock-latched
peak-current rule on the sum current `iL1 + iL2`: the switch starts ON at the clock edge,
opens when the sum current reaches `Iref`, and remains OFF until the next period.

Typical uses:

- fourth-order switching-map continuation;
- period-doubling and border-collision studies in `Iref`;
- two-parameter `(Iref, R)` or `(Iref, Vin)` operating maps.

The Cuk defaults follow Debbat, El Aroudi, and Bouyadjra (2012). The SEPIC defaults follow
Debbat, El Aroudi, Giral, and Martinez-Salamero (2002), including the first flip near
`Iref = 5.25 A`. The Cuk converter's first flip at the catalog defaults (`Vin = 15 V`) sits
near `Iref ≈ 3.0 A`, consistent with the lossless steady-state peak-current relation at that
input voltage; at the source paper's `Vin = 20 V` the exact stroboscopic map places the first
flip at `Iref ≈ 3.99 A`, matching the paper's reported ~4.0 A.

## Switching-map generator

`switching_map(desc)` generates a `DiscreteMap` from a `SwitchingCircuitDescription` — an ordered
list of `AffineModeSpec` values (per-mode affine state-space `{A, b}` plus timing) — without
hand-deriving the period-advance formula.

| Constructor/type | Purpose |
| --- | --- |
| `AffineModeSpec(A, b; duration, boundary, events)` | One operating mode |
| `SwitchingCircuitDescription(modes, period; param_names, name, state_dim, default_params)` | Ordered list of modes + clock |
| `switching_map(desc)` | Generate a ForwardDiff-compatible `DiscreteMap` |
| `buck_converter_description()` | Description reproducing `buck_converter()`, with an optional clock parameter and comparator blanking |
| `boost_converter_description()` | Description reproducing `boost_converter()`, with an optional clock parameter |
| `cuk_converter_description()` | Description used by `cuk_converter()` |
| `sepic_converter_description()` | Description used by `sepic_converter()` |

`A` and `b` are constant `SMatrix`/`SVector` values or parameter-dependent callables
`p -> SMatrix` / `p -> SVector`. `SwitchingCircuitDescription` infers the state dimension from
constant modes; pass `state_dim` when every mode is parameter-dependent. The optional
`boundary = (x_flow, p) -> SVector` overrides the
state at the end of an intermediate mode — used, for example, to enforce the comparator trip
condition `I = Iref` in the buck converter. Intermediate-mode durations are clamped to
`[0, remaining]`; the final mode consumes the remaining period exactly.

The generated map handles arbitrary finite state dimension by exponentiating the augmented
Duhamel matrix for `dx/dt = A*x + b`. Singular, defective, and nilpotent mode matrices use the
same exact affine-flow path as nonsingular matrices.

## Vilnius oscillator

Continuous ODE oscillator with a Poincare-section workflow. Supports phase portrait, brute-force, continuation, atlas, skeleton, power-spectrum, codim-2, and 2D map analyses.

Typical uses:

- ODE continuation on a Poincare map;
- adaptive atlas discovery;
- phase-portrait inspection;
- paired time-tail / FFT spectra at fixed parameter points;
- variational derivative comparisons.

## Colpitts oscillators

Three variants are exposed:

| Variant | Constructor | Notes |
| --- | --- | --- |
| Simple | `colpitts_simple_oscillator` | Piecewise-linear transistor approximation |
| Exponential | `colpitts_exponential_oscillator` | Exponential transistor current law |
| Dynamic beta | `colpitts_dynamic_beta_oscillator` | Exponential model with current-dependent gain |

Common parameter studies sweep beta, voltage, or capacitance values. The example scripts include document-reproduction phase portraits and atlas/continuation windows.

## Ikeda map

Two-dimensional optical ring-cavity map. Parameters `a` and `b` define the phase law; `u` is the feedback/loss magnitude.

Typical uses:

- period-doubling and chaos as `u` increases;
- multistability and quasiperiodic/neutral map diagnostics;
- dense 2D `(u, b)` maps;
- basins around coexisting regimes.

## Rossler oscillator

Canonical continuous chaotic ODE. The standard cascade is usually studied by sweeping `c` while holding `a = b = 0.2`.

Typical uses:

- phase portraits at canonical chaotic parameters;
- ODE continuation with multipliers;
- 2D `(c, a)` maps;
- one- or multi-point power spectra along `c`;
- Lyapunov diagnostics on period `0` cells.

## Memristive diode bridge band-pass-filter circuit

Third-order memristive diode-bridge BPF chaotic circuit. Parameter `a` is the primary bifurcation parameter and `k` is a secondary feedback parameter. The model is known for multistability under different initial conditions.

Typical uses:

- multiseed 2D maps;
- basins of attraction;
- period and chaos windows near the reported `a` ranges;
- ODE phase portraits and Poincare-map analysis.

## Adding a built-in system

Analyzing your own system does not require modifying the package — construct a `DiscreteMap` or
`ContinuousODE` directly and pass it to any analysis; see "Adding a system in code" in
[`julia-package.md`](julia-package.md).

To contribute a new built-in system to the package:

1. Add a constructor under `src/systems/`.
2. Include and export it from `src/DynamicsKit.jl`.
3. Add system tests in `test/test_systems.jl`.

To also surface the system in the browser workbench, add a catalog spec in the separate
[DynamicsKitWorkbench.jl](https://github.com/victor-ci/DynamicsKitWorkbench.jl) package, where the workbench catalog lives.
