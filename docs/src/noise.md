# Clock jitter and circuit noise

Noise makes a periodic circuit deviate from its orbit, and strong noise can drive it out of the orbit altogether. This
page shows how to find out what a circuit does at a given noise level, and how much noise it tolerates.

## A converter with clock jitter

The period of a real clock varies slightly from cycle to cycle, which is called jitter. [`noise_regime`](@ref)
simulates a circuit with such noise. Here the clock of a boost converter has an rms jitter of 0.1 % of its period,
described by [`CycleNoise`](@ref):

```@example noise
using DynamicsKit, Plots

converter = boost_converter(clock_parameter=true)    # adds the clock period (s)
operating_point(Iref; slope=0.0) = [Iref, 10.0, 20.0, slope, 100e-6]
start = [15.0, 0.8]

for slope in (0.0, 1000.0)
    result = noise_regime(converter, operating_point(1.7; slope), CycleNoise(:T, 0.001);
                          initial_point=start)
    println("slope compensation ", slope, " A/s: ", result.regime, ", rms deviation ",
            round(1000 * result.scatter[1, 1]; digits=1), " mV")
end
```

The converter stays in period 1 in both cases, but slope compensation makes it about eight times less sensitive. At
1.7 A the converter is just below its first period doubling, where every deviation decays slowly. Slope compensation
moves it away from there.

Compare the rms deviation with the ripple that your circuit may have. `:periodic` alone does not mean that the noise
is acceptable.

## Read the regime

A noisy orbit never repeats exactly, so its period cannot be read directly. Two other quantities define the regime:
the largest Lyapunov exponent, and the number of escapes. An escape means that the circuit has left its orbit and
would not return by itself, or would return shifted by one or more cycles.

| `regime` | Meaning |
| :--- | :--- |
| `:periodic` | the circuit never left its orbit |
| `:intermittent` | the noise drove it off the orbit at least once, but it spent more than half of the cycles on the orbit |
| `:chaotic` | the exponent is positive, and the circuit has no orbit to stay on or was mostly away from it |
| `:irregular` | the circuit does not stay on an orbit, but the exponent is negative, so the motion is not chaotic |
| `:undetermined` | the sign of the exponent is not certain; simulate more `cycles` |

The remaining values mean that the circuit diverged, stopped oscillating or could not be simulated.

## How much noise is acceptable

A circuit that stays on its orbit for ten seconds of simulated time may still leave it after an hour. The time between
escapes is therefore the better measure. [`escape_rate`](@ref) measures this time. The example uses the period-3
window at 4.87 A and a jitter of 0.3 to 1 %, which is 3 to 10 times the level above:

```@example noise
levels = escape_rate(converter, operating_point(4.87), CycleNoise(:T, 0.001);
                     initial_point=start, factors=[3, 4, 5, 6, 8, 10])

escaped = filter(level -> level.escapes > 0, levels.levels)
jitter = [0.1 * level.factor for level in escaped]
time = [1 / level.rate for level in escaped]
shortest = [1 / level.upper for level in escaped]
longest = [1 / level.lower for level in escaped]
plot(jitter, time; yerror=(time .- shortest, longest .- time), yscale=:log10,
     marker=:circle, legend=false, xlabel="rms clock jitter (%)",
     ylabel="cycles between escapes")
savefig("noise-escapes.png"); nothing # hide
```

![Average number of cycles between escapes against the clock jitter](noise-escapes.png)

The time between escapes falls steeply, by a factor of more than 100 between 0.4 and 0.6 % jitter. The bars show the
95 % confidence interval.

The acceptable noise thus depends on how long the circuit must run. [`acceptable_noise`](@ref) takes the number of
cycles and returns the largest of the tested levels at which an escape has a probability of at most 5 %:

```@example noise
limit = acceptable_noise(levels, 1_000)
println("acceptable for 1000 cycles: ", 100 * only(limit.noise).amplitude, " % jitter")
```

Longer operation needs a longer simulation, about `60 N` cycles at each level for a limit that holds for `N` cycles. The
figure compares clock jitter with noise on the current reference for 100,000 cycles. It was drawn by the script
[`cycle_noise.jl`](https://github.com/victor-ci/DynamicsKit.jl/blob/main/docs/examples/cycle_noise.jl):

![Average number of cycles between escapes for clock jitter and reference noise](assets/cycle-noise.png)

Compared in per cent of the nominal value, the converter is about eight times more sensitive to noise on the current
reference than to clock jitter.

## Spread-spectrum clocks

Some converters vary their clock on purpose, to spread their interference over more frequencies. To check what the
converter does with such a clock, give the variation as a `sequence`, which is then repeated:

```@example noise
triangle = [abs(4 * n / 100 - 2) - 1 for n in 0:99]
clock = CycleNoise(:T, 0.05; sequence=triangle)    # ±5 % over 100 cycles
result = noise_regime(converter, operating_point(2.9), clock; initial_point=start)
println(result.regime, ", exponent ", round(result.exponent; digits=2), " per cycle")
```

The converter is as chaotic with this clock as without it.

## Noise in a circuit equation

[`CircuitNoise`](@ref) adds noise to a differential equation, for example the noise of an amplifier or a resistor. The
figure compares two periodic windows of the Vilnius oscillator, a simple chaotic circuit with one amplifier. A cycle
is now one return to the Poincaré section:

![Average number of cycles between escapes for a wide and a narrow window](assets/circuit-noise.png)

A narrow window is lost at a much lower noise level than a wide one. In the narrow period-6 window the circuit escapes
about once in 100 cycles when the noise is 30 times that of the amplifier. In the wide period-4 window this takes 1500
times the noise of the amplifier.

At 10 times the noise of the amplifier no escape occurred in 4000 cycles, even in the narrow window. For longer
operation, simulate more cycles, as described in [How much noise is acceptable](#How-much-noise-is-acceptable).

The figure above was drawn by the script
[`circuit_noise.jl`](https://github.com/victor-ci/DynamicsKit.jl/blob/main/docs/examples/circuit_noise.jl), where the
noise density of a datasheet is also converted to the units of the equations.

Choose a Poincaré section that the orbit crosses at a clear angle in every turn, and set its direction to `:up` or
`:down`. Otherwise the noise itself adds or removes crossings.

## Settings that matter

- **`kind` of jitter.** The default, `:independent`, describes a free-running oscillator, whose timing errors add up
  from cycle to cycle. If your clock is locked to a stable reference, use `:edge`.
- **`bandwidth`** of [`CircuitNoise`](@ref). About ten times the oscillation frequency is usually enough. To check,
  double the bandwidth and compare the results.

Supply ripple and interference are often stronger than the noise of the parts. They are not random, so `CircuitNoise`
describes them only roughly.

All functions and settings are in the [reference](@ref api-noise).
