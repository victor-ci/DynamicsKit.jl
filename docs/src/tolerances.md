# Component tolerances

No two circuits are exactly alike, because every part differs a little from its nominal value. To find out how many
circuits will work, the functions on this page simulate many of them with random part values. The working fraction is
called the yield.

## How many circuits work

A [`CircuitPart`](@ref) has a nominal value and a relative tolerance. The function `build` turns the random values
into a circuit. Our boost converter works if it runs in period 1, its normal operation:

```@example tolerances
using DynamicsKit, Plots

parts(Iref) = [
    CircuitPart(:L, 1e-3, 0.20),
    CircuitPart(:C, 12e-6, 0.20),
    CircuitPart(:R, 20.0, 0.05),
    CircuitPart(:E, 10.0, 0.05),
    CircuitPart(:Iref, Iref, 0.05),
]
build(slope) = v -> (boost_converter(L=v.L, C=v.C), [v.Iref, v.E, v.R, slope])
period_one(point) = point.period == 1
start = [[15.0, 0.8]]    # output voltage (V), inductor current (A)

circuits = component_monte_carlo(build(0.0), parts(1.6); n=1000, initial_points=start)
yield = accepted_fraction(period_one, circuits)
println("working: ", yield.accepted, " of ", yield.circuits)
println("95 % confidence interval: ", round(yield.lower; digits=3), " to ",
        round(yield.upper; digits=3))
```

About 15 % of the converters do not work at a nominal current of 1.6 A. With exact parts the period doubles only at
about 1.71 A, but the tolerances move this point.

The usual remedy is slope compensation, which lowers the current reference steadily during each clock period. With
1000 A/s nearly all converters work up to 1.9 A:

```@example tolerances
references = 1.3:0.05:2.0
figure = plot(; xlabel="nominal current reference (A)", ylabel="working circuits (%)",
              legend=:bottomleft)
for slope in (0.0, 1000.0)
    yields = [accepted_fraction(period_one, component_monte_carlo(
                  build(slope), parts(Iref); n=1000, initial_points=start))
              for Iref in references]
    share = 100 .* getproperty.(yields, :fraction)
    below = share .- 100 .* getproperty.(yields, :lower)
    above = 100 .* getproperty.(yields, :upper) .- share
    plot!(figure, references, share; ribbon=(below, above), marker=:circle,
          label="slope compensation $(round(Int, slope)) A/s")
end
savefig(figure, "tolerance-yield.png"); nothing # hide
```

![Fraction of working converters against the nominal current reference](tolerance-yield.png)

The shaded band is the 95 % confidence interval for the random choice of the circuits. It does not include errors of
the model or of the assumed tolerances.

!!! note "Circuits without a clear result"
    The result of [`accepted_fraction`](@ref) has two more lists. `failed` contains the circuits that diverged, stopped
    oscillating or could not be simulated. They always count as not working. `unconfirmed` contains circuits that look
    periodic although no stable periodic orbit was found. For a chaos source use the rule
    `point -> point.closure_period == 0`, which excludes the unconfirmed ones. The fields of `point` are listed at
    [`OperatingPointResult`](@ref).

## Which parts matter

[`part_influence`](@ref) compares the part values of the working circuits with those of the others:

```@example tolerances
for part in part_influence(period_one, circuits)
    println(rpad(part.part, 5), " separation ", round(part.separation; digits=2),
            ", chance level ", round(part.chance_level; digits=2))
end
```

The separation tells how differently the values of a part are distributed in the two groups, from 0 to 1
(Kolmogorov-Smirnov distance). For a part without any influence, it exceeds the chance level in at most 5 % of cases.
Here the separation of all five parts lies above it. The capacitor has the largest separation, so a capacitor with a
tighter tolerance helps most.

## How wide the tolerances may be

Parts with tight tolerances cost more. [`widest_tolerance`](@ref) takes the tolerances that you can buy and finds the
widest ones with which at most 5 % of the circuits fail:

```@example tolerances
grades = [[:L, :C] => [0.05, 0.10, 0.20], [:Iref] => [0.01, 0.02, 0.05]]
search = widest_tolerance(build(0.0), parts(1.55), grades;
                          accept=period_one, initial_points=start)
println("widest: ", search.widest)
for test in widest_tolerance_summary(search)
    println(test.tolerances, " ", test.decision, " after ", test.circuits, " circuits")
end
```

The converter accepts ±10 % for `L` and `C` together with ±5 % for the reference. If `widest` lists several
combinations, you can choose between them, for example a wide capacitor with a tight reference or the reverse.

`:undecided` means that the tested circuits did not settle the question, usually because the share of failures is
close to the limit. A larger `n` can help.

If `widest` is empty, even the tightest combination was not accepted. Then try another operating point, or use
[`part_influence`](@ref) to see whether a part outside the list causes the failures.

Each test stops as soon as the decision is clear, so its share of failures is not a good estimate of the yield. Run
[`component_monte_carlo`](@ref) for the final choice.

## Settings that matter

- **Distribution.** Choose `:uniform` if you know only the tolerance, and `:gaussian` if most parts are close to the
  nominal value.
- **Parts from one reel** often deviate in the same direction. Describe this with `lot` and `lot_tolerance`, and set
  `circuits_per_lot` to the number of circuits built from one reel.
- **`iterations`** in [`OperatingPointConfig`](@ref). A circuit can look chaotic for a long time before it settles on
  a periodic orbit. For a chaos source, repeat the run with more iterations before you rely on the yield.
- **`initial_points`.** Give several if the circuit can start from different states. It must then work from all of
  them.

## A quick estimate from a bifurcation map

A [`bifurcation_map`](@ref) that you already have can give a first answer without new simulations.
[`tolerance_regime_map`](@ref) estimates how likely the circuit keeps its regime (its period, or chaos) when both
parameters deviate, and [`regime_boundary_distances`](@ref) shows how far each point is from the next change.

Both are only as fine as the map. For a chaos source also pass `status_codes` or `cells`, because the period alone
does not separate chaos from a failed simulation.

The next question is whether the working circuits [keep working](drift.md) as they warm up and age. All functions and
settings are in the [reference](@ref api-tolerances).
