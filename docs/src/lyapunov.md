# Lyapunov exponents and spectra

In a sweep, chaos and a very long period can look the same. The largest Lyapunov exponent separates them. It measures
whether two neighbouring orbits move apart (positive, chaos) or together (negative, periodic motion).

## Along one parameter

```@example lyapunov
using DynamicsKit, Plots

henon = henon_map()
line = LyapunovConfig(param_min=1.0, param_max=1.4, param_steps=800,
                      fixed_params=[1.0, 0.3], transient=1000, iterations=4000)
exponents = lyapunov_diagram(henon, line)
plot_lyapunov_diagram(exponents; title="", xlabel="a", ylabel="largest exponent")
savefig("lyapunov-henon.png"); nothing # hide
```

![Largest Lyapunov exponent of the Hénon map](lyapunov-henon.png)

The Hénon map is periodic up to about ``a = 1.06`` and mostly chaotic afterwards. The deep drop near ``a = 1.24`` is a
window in which the motion has period 7. Smaller drops are narrower windows, and more of them appear with a finer step.

For a grid of two parameters use [`lyapunov_field`](@ref) with the settings of a [two-parameter
map](sweeps.md#Two-parameters). Set `lyapunov_transient` and `lyapunov_iterations` as well, because the default estimate
is short.

## All exponents

A system has as many exponents as state variables. [`lyapunov_spectrum`](@ref) computes them at one parameter point:

```@example lyapunov
spectrum = lyapunov_spectrum(henon, LyapunovSpectrumConfig(steps=100_000);
                             params=[1.4, 0.3])
println("exponents: ", round.(spectrum.exponents; digits=3))
println("sum:       ", round(sum(spectrum.exponents); digits=6),
        ", exact value ln(0.3) = ", round(log(0.3); digits=6))
```

The sum tells how fast areas shrink. The Hénon map shrinks every area by the factor ``b``, so the sum must be ``\ln b``.

For a differential equation one exponent must be close to zero, because a shift along the orbit neither grows nor
shrinks. The exception is a motion that ends at rest. The Rössler system has such an exponent close to zero:

```@example lyapunov
rossler = rossler_oscillator()
chaos = [0.2, 0.2, 5.7]    # a, b, c
settings = LyapunovSpectrumConfig(transient=200, steps=4000, renorm_dt=1.0)
flow = lyapunov_spectrum(rossler, settings; params=chaos)
println("exponents: ", round.(flow.exponents; digits=3))
```

If the sum or the zero exponent is not accurate enough, increase `steps`.

## Phase portrait and power spectrum

A phase portrait shows the shape of the motion, and a power spectrum shows its frequencies:

```@example lyapunov
window = PhasePortraitConfig(time_stop=600.0, tail_fraction=0.5)
signal = PowerSpectrumConfig(time_stop=4000.0, dt=0.1, tail_fraction=0.5)
panels = map(([0.2, 0.2, 3.5], chaos)) do params
    portrait = phase_portrait(rossler, window; params)
    spectrum = power_spectrum(rossler, signal; params)
    left = plot_phase_portrait(portrait; title="c = $(params[3])", legend=false,
                               show_poincare=false, xlabel="x", ylabel="y")
    right = plot(spectrum.frequency, 10 .* log10.(spectrum.power ./ maximum(spectrum.power));
                 xlims=(0, 0.6), ylims=(-100, 5), legend=false,
                 xlabel="frequency", ylabel="power of x (dB)")
    plot(left, right)
end
plot(panels...; layout=(2, 1), size=(800, 700))
savefig("lyapunov-rossler.png"); nothing # hide
```

![Phase portraits and power spectra of the Rössler system for c = 3.5 and c = 5.7](lyapunov-rossler.png)

At ``c = 3.5`` the orbit closes after two turns. Its spectrum has sharp lines at multiples of half the turning
frequency. At ``c = 5.7`` the orbit never closes, and a broad background appears between the lines.
[`spectral_flatness`](@ref) condenses this into one number, which is useful for comparing signal sources.

A broad spectrum alone does not prove chaos, because noise has one too. Use the exponent to decide.

## Settings that matter

- **`iterations`, `steps` or, for a field, `lyapunov_iterations`.** The estimate is an average over the orbit. Repeat it
  with twice the length and compare.
- **`neutral_tolerance`.** An exponent this close to zero is called neutral. It can belong to quasiperiodic motion (two
  independent frequencies) or to a point near a bifurcation.
- **`method`.** By default the library picks the method. The variational method uses the derivative of the equations and
  is the more accurate one. The library compares two neighbouring trajectories if the equations cannot be differentiated
  automatically, and always in `lyapunov_diagram` of a differential equation.
- **Units.** Exponents of a map are per iteration. For a differential equation they are per return to the section in
  `lyapunov_diagram` and per unit of time in `lyapunov_spectrum` and, by default, in `lyapunov_field`.

## Limits

An exponent describes one parameter value and one attractor. A positive value does not exclude a periodic window beside
it. To examine a whole interval, see [Robust chaos](robust-chaos.md).

[Benettin et al. (1980)](https://doi.org/10.1007/BF02128237) describe the method for all exponents. All functions and
settings are in the [reference](@ref api-lyapunov).
