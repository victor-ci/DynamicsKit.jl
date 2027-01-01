# Drift with temperature and ageing

A circuit that works when it is new can fail when it warms up or ages. To see how often this happens,
[`component_drift`](@ref) simulates random circuits, keeps those that work, and follows each of them while the
temperature, the age or another condition changes.

## An ageing capacitor

The output capacitor of a boost converter loses capacitance over the years. This brings the converter closer to its
first period doubling. The function `build` now receives the part values and the operating hours:

```@example drift
using DynamicsKit, Plots

# Aluminium electrolytic capacitor: ±20 %, at most 25 % loss after 6000 h at 105 °C,
# twice the life for every 10 °C less. Assumed operation at 65 °C.
life = 6000 * 2^((105 - 65) / 10)
parts = [
    CircuitPart(:C, 12e-6, 0.20),
    CircuitPart(:loss, 0.125, 0.999),        # 0.125 ± 99.9 %: 0 to 25 % loss
    CircuitPart(:L, 1e-3, 0.10),
    CircuitPart(:Iref, 1.5, 0.05),
    CircuitPart(:E, 10.0, 0.02),
    CircuitPart(:R, 20.0, 0.05),
]
function build(slope)
    return function (v, hours)
        aged = v.C * (1 - v.loss * hours / life)
        return boost_converter(L=v.L, C=aged), [v.Iref, v.E, v.R, slope]
    end
end

figure = plot(; xlabel="operating hours", ylabel="still working (%)", ylims=(88, 101),
              legend=:bottomleft)
for slope in (0.0, 1000.0)
    result = component_drift(build(slope), parts, range(0, life; length=7);
        accept=point -> point.period == 1, initial_points=[[15.0, 0.8]])
    in_service = surviving_fraction(result)
    println("slope compensation ", slope, " A/s: ", in_service.survived, " of ",
            in_service.circuits, " keep working")
    plot!(figure, result.conditions, 100 .* in_service.by_condition; marker=:circle,
          label="slope compensation $(round(Int, slope)) A/s")
end
savefig(figure, "drift-ageing.png"); nothing # hide
```

![Fraction of converters that still work against the operating hours](drift-ageing.png)

Without slope compensation about 10 % of the working converters fail before the end of the capacitor's life. With a
slope compensation of 1000 A/s all of them keep working.

The capacitor data come from the datasheets of
[Rubycon](https://www.rubycon.co.jp/wp-content/uploads/catalog-aluminum/ZLH.pdf) and
[Nichicon](https://www.nichicon.co.jp/english/products/pdf/aluminum.pdf). They give the loss at the end of life but not
its course over time, so we assume a steady loss.

## Read the result

[`surviving_fraction`](@ref) counts only circuits that worked at the start. For the share of all circuits built,
multiply by the fraction that worked then:

```julia
at_start = accepted_fraction(accept, result.at_reference).fraction
at_start * surviving_fraction(result).fraction
```

[`first_failures`](@ref) lists where each circuit fails, and [`part_influence`](@ref) shows which parts cause the
failures.

At every condition a circuit is tested twice: switched on there (`from_initial`) and still running from the previous
condition (`from_previous`). The steps between the conditions are then halved, and `refinement` lists how many
circuits survive before and after each halving. The result is not final yet in these cases:

| What you see | What to do |
| :--- | :--- |
| the last values in `refinement` still change | use more conditions or a larger `max_halvings` |
| a circuit fails only from `from_initial` or only from `from_previous` | repeat this circuit with more `iterations` and smaller steps; if the difference stays, two attractors coexist |

## An oscillator from 0 to 60 °C

The Vilnius oscillator is a simple chaotic circuit with one amplifier. As a chaos source it must stay chaotic at every
temperature. The figure compares two operating points, each trimmed at 25 °C:

![Fraction of Vilnius oscillators that stay chaotic against the temperature](assets/component-drift.png)

The operating point makes a large difference. It is set by the gain of the amplifier (`a`) and the ratio of the two
capacitances (`ε`). Of the oscillators that are chaotic at 25 °C, only 23 % stay chaotic over the whole range at the
first point (10 of 44), but 83 % at the second (50 of 60). The 95 % confidence intervals are 11 to 38 % and 71 to 92 %.
The lowest point of the first curve is higher than 23 %, because some oscillators fail only when they are cooled and
others only when they are heated.

At the second point most failures occur near 60 °C. They come from the losses of the inductor, which rise with
temperature, together with the change of the diode voltage. The value of the losses is assumed here, so measure them
for your own inductor.

The temperature data of all parts and their datasheets are in the script
[`component_drift.jl`](https://github.com/victor-ci/DynamicsKit.jl/blob/main/docs/examples/component_drift.jl).

## Settings that matter

- **The drift law in `build`.** Datasheets mostly state limits, so a calculation with them describes the worst case.
  Vary the values that you had to assume to see how much they matter.
- **`follow`.** By default a circuit must work both when it is switched on at a condition and when it stayed on since
  the previous one. Set `follow=false` for equations that depend on time.
- **`max_halvings`.** The steps between the conditions are halved until the result settles, which can take much longer
  than a single pass. Start with `max_halvings=0` and few circuits.
- **Several conditions at once.** For a circuit that ages and heats up, let the condition run from 0 to 1 and compute
  both quantities from it in `build`.

## Drift laws from manufacturers

| Part | Law | Source |
| :--- | :--- | :--- |
| Thin-film resistor | `ΔR/R = d0 * 2^((T - T0) / 30) * (t / t0)^(1/3)`, film temperature `T` in °C, drift `d0` after `t0` hours at `T0` | [Vishay 28809](https://www.vishay.com/docs/28809/driftcalculation.pdf) |
| X7R ceramic capacitor | `C = C0 * (1 - A/100 * log10(t))`, `A` in percent per decade, `t` in hours; restarts when heated above the Curie point; the loss is larger with a DC voltage | [Vishay 45263](https://www.vishay.com/docs/45263/timedepcapdrix7rmlccexptoconstdcbiasvolt.pdf) |
| Aluminium electrolytic capacitor | life doubles for every 10 °C below the rated temperature, down to 40 °C; no law for the loss before the end of life | [Nichicon CAT.8101H](https://www.nichicon.co.jp/english/products/pdf/aluminum.pdf) |

A temperature coefficient can be zero, but the tolerance of a [`CircuitPart`](@ref) is relative to its nominal value.
Therefore add 1 to the coefficient and subtract it again in `build`: ±100 ppm/K becomes `CircuitPart(:tc, 1.0,
100e-6)`, and 0 to 700 ppm/K becomes `CircuitPart(:tc, 1 + 350e-6, 350e-6)`.

All functions and settings are in the [reference](@ref api-drift).
