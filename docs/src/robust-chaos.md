# Robust chaos

A chaos source should stay chaotic when its operating point moves a little. Its chaos is called robust if no other
attractor exists beside it and no periodic window interrupts it. A periodic window is a range of parameter values
where the motion becomes periodic again. Such windows can be so narrow that they fall between two values of a
bifurcation diagram, which is why [`robust_chaos_certificate`](@ref) examines an interval in three different ways.

## Examine an interval

We use the [`boost_converter`](@ref) and vary its current reference ``I_\mathrm{ref}``. Its state is `[V, I]`, the
output voltage and the inductor current. The function `settings` prepares the three checks for one interval: the
Lyapunov exponent at 201 values, a search for stable orbits up to period 8 (called an atlas), and a grid of starting
points at the middle of the interval.

```@example robust
using DynamicsKit, Plots

converter = boost_converter()
operating_point(Iref) = [Iref, 10.0, 20.0, 0.0]    # Iref (A), E (V), R (Ω), slope (A/s)

function settings(from, to; steps=200)
    middle = (from + to) / 2
    sweep = (param_min=from, param_max=to, param_steps=steps,
             fixed_params=operating_point(middle))
    return RobustChaosConfig(
        lyapunov=LyapunovConfig(; sweep...),
        atlas=AtlasConfig(
            periods=collect(1:8),
            brute_force=BruteForceConfig(; sweep...),
            continuation=ContinuationConfig(p_min=from, p_max=to,
                                            dsmax=(to - from) / 50),
            recon_precision=1e-6),
        basins=BasinsConfig(
            bif_param=middle, fixed_params=operating_point(middle),
            x_min=5.0, x_max=30.0, y_min=0.0, y_max=middle,
            x_steps=20, y_steps=20, precision=1e-6))
end

intervals = [(3.0, 3.6), (3.7, 4.3), (4.5, 5.1)]
certificates = [
    robust_chaos_certificate(converter, settings(a, b); initial_point=[15.0, 0.8])
    for (a, b) in intervals]
for (interval, c) in zip(intervals, certificates)
    println(interval, ": ", c.overall_verdict, ", Lyapunov ", c.lyapunov_verdict,
            ", atlas ", c.atlas_verdict, ", basin ", c.basin_verdict)
end
```

From 3.0 to 3.6 A the converter passes all three checks, so the interval is certified (green). The other two intervals
fail at least one check and are called fragile (red):

```@example robust
whole = (param_min=2.6, param_max=5.4, param_steps=700,
         fixed_params=operating_point(2.6))
sweep = brute_force_diagram(converter, BruteForceConfig(; whole...);
                            initial_point=[15.0, 0.8])
exponents = lyapunov_diagram(converter, LyapunovConfig(; whole...);
                             initial_point=[15.0, 0.8])
top = plot_brute_force(sweep; title="", xlabel="", ylabel="output voltage (V)")
bottom = plot_lyapunov_diagram(exponents; title="", xlabel="current reference (A)",
                               ylabel="Lyapunov exponent", legend=false)
for panel in (top, bottom), (interval, c) in zip(intervals, certificates)
    color = c.overall_verdict === :certified ? :green : :red
    vspan!(panel, collect(interval); color, alpha=0.15, label="")
end
plot(top, bottom; layout=(2, 1), size=(700, 620))
savefig("robust-chaos.png"); nothing # hide
```

![Bifurcation diagram and Lyapunov exponent with one certified and two fragile intervals](robust-chaos.png)

## Read the verdict

| Check | Question | Fails if |
| :--- | :--- | :--- |
| Lyapunov | Is the exponent positive at every sampled value? | the exponent of a sample is not clearly positive |
| Atlas | Does a search for periodic orbits find a stable one? | it finds one |
| Basin | Do all starting points lead to chaos at the middle of the interval? | one of them leads to a motion that is not chaotic |

An interval is `:certified` if it passes all three checks and `:fragile` if it fails one. It is `:inconclusive` if a
check could not be decided. A certificate is numerical evidence for the sampled values. A window between two samples can
remain undetected.

The two fragile intervals fail in different ways:

- **4.5 to 5.1 A:** all three checks fail, because a wide window of period 3 lies in the interval.
- **3.7 to 4.3 A:** only the exponent fails. One of its 201 samples lies in a window that is 4 mA wide. The atlas missed
  this window: it samples only 80 values by default (`recon_steps`) and needs at least three of them inside a window.

The interval from 3.7 to 4.3 A also contains other narrow windows, which all three checks missed. The one near 4.06 A
even contains three of the samples, but the circuit still looked chaotic there because the transient was too short. If
your design depends on a certificate, repeat it with a longer transient and smaller steps.

## Settings that matter

- **Step.** Make it smaller than the narrowest window that would disturb your circuit, with `param_steps` for the
  exponent and `recon_steps` for the atlas.
- **`transient`.** In a narrow window the circuit can look chaotic for a long time before it settles, so a longer
  transient finds more windows.
- **`precision` and `recon_precision`.** A chaotic orbit sometimes returns so close to an earlier point that it looks
  periodic. If a verdict rests on a few such points, use a smaller value, as in the example.


## Chaos over a region

A supply voltage or a load usually varies as well. [`robust_chaos_region_certificate`](@ref) finds the chaotic regions
in a plane of two parameters and applies the same three checks to each:

```@example robust
plane = BifurcationMapConfig(a_min=3.0, a_max=3.6, a_index=1, a_steps=20,
                             b_min=9.5, b_max=10.5, b_index=2, b_steps=20,
                             base_params=operating_point(3.3), precision=1e-6)
checks = settings(3.0, 3.6)
region_settings = RobustChaosRegionConfig(
    map=plane, lyapunov_field=plane, atlas=checks.atlas, basins=checks.basins,
    adaptive=AdaptiveMapConfig(total_budget=2000, max_depth=2))
result = robust_chaos_region_certificate(converter, region_settings;
                                         initial_point=[15.0, 0.8])
for region in result.regions
    println(region.verdict, ": Iref ", region.a_min, " to ", region.a_max, " A, E ",
            region.b_min, " to ", region.b_max, " V")
end
```

The whole rectangle is certified, so the result also holds for the sampled supply voltages between 9.5 and 10.5 V. For
more than two parameters, simulate circuits with random values, as described in [component tolerances](tolerances.md).

## Design a chaos source

[`design_chaos_source`](@ref) searches for component values that give both a certified interval and a useful signal.
Here it chooses the supply voltage and the load. The converter must be chaotic from 3.0 to 3.6 A, with an amplitude of
at least 15 V peak to peak and a broad spectrum:

```@example robust
design = ChaosDesignConfig(
    operating_config=settings(3.0, 3.6; steps=60),
    variables=[ChaosDesignVariable(:E, 2, 6.0, 14.0),
               ChaosDesignVariable(:R, 3, 12.0, 30.0)],
    target=ChaosDesignTarget(min_amplitude=15.0, min_spectral_flatness=0.45),
    signal=ChaosDesignSignalConfig(state_index=1),
    samples_per_axis=4,
    refinement_levels=1,
)
using Logging # hide
result = with_logger(NullLogger()) do # hide
result = design_chaos_source(converter, design; initial_point=[15.0, 0.8])
end # hide
best = result.best_candidate
println("feasible: ", best.feasible)
println("E = ", best.design_values[1], " V, R = ", best.design_values[2], " Ω")
println("amplitude ", round(best.amplitude; digits=1), " V, spectral flatness ",
        round(best.spectral_flatness_value; digits=2))
```

The search finds a design that meets all requirements: a supply of 6 V and a load of 28 Ω. The spectral flatness
describes how evenly the power is spread over the frequencies. It is near 0 for a few sharp lines and about 0.56 for
white noise.

Always check `feasible`. If no candidate meets the requirements, the best of the others is returned. The search tries
the points of a grid, so a better design can exist between them.

The search can print many `Failure to converge` messages, which are left out here. They mean that a branch of orbits
could not be followed further, for example because the converter switches differently from that point on. The verdict
takes this into account.

## Background

Chaos without periodic windows is possible in systems that switch, as [Banerjee, Yorke and Grebogi
(1998)](https://doi.org/10.1103/PhysRevLett.80.3049) showed. Smooth systems usually have many narrow windows. For them
the question is whether a window is wide enough to matter in the circuit. [Iheanacho et al.
(2027)](https://doi.org/10.3390/electronics0004707946) answer it for the Vilnius oscillator.

All functions and settings are in the [reference](@ref api-robust-chaos).
