# Finding periodic windows

A periodic window is a range inside a chaotic region where the motion is periodic. [`continuation_atlas`](@ref) searches
an interval for such windows and computes the branches of their orbits. The result is called an atlas.

## Windows of the Hénon map

```@example atlas
using DynamicsKit, Plots

sys = henon_map()
sweep = BruteForceConfig(param_min=1.2, param_max=1.32, param_steps=600,
                         fixed_params=[1.2, 0.3], iterations=440, transient=400)
steps = ContinuationConfig(p_min=1.2, p_max=1.32, dsmax=0.005)
atlas = continuation_atlas(sys, AtlasConfig(periods=1:7, recon_steps=600,
                                            brute_force=sweep, continuation=steps))
for window in atlas.windows
    println("period ", window.period, ": a = ", round(window.param_min; digits=4), " to ",
            round(window.param_max; digits=4), ", ", window.status)
end
```

The interval contains two windows in which the motion has period 7. Their limits are the first and the last sampled
value with this period, so they are as fine as the sampling.

The plot shows the first window with the branches of the atlas:

```@example atlas
diagram = brute_force_diagram(sys, sweep)
plot_overlay(diagram, atlas_branches(atlas); system=sys, params=[1.2, 0.3], title="",
             xlabel="a", ylabel="x", xlims=(1.22, 1.275), legend=(0.4, 0.3))
savefig("atlas-henon.png"); nothing # hide
```

![The first period-7 window of the Hénon map with its branches](atlas-henon.png)

The window opens at a fold, where a stable and an unstable orbit appear together. The stable orbit then doubles its
period again and again until the motion is chaotic.

## Reading the result

| `status` of a window | Meaning |
| :--- | :--- |
| `:recovered` | branches cover at least 75 % of the window (set by `coverage_threshold`) |
| `:partial` | branches cover less than that |
| `:failed` | no branch was found |
| `:unattempted` | not searched, because a limit of the configuration was reached |

`atlas.gaps` lists the parts without a branch, each with a `reason`. The reason `:low_confidence` is usually harmless: a
finer sweep did not show the period there.

## How it works

1. A first sweep (reconnaissance) with `recon_steps` samples finds the period at each parameter value.
2. Neighbouring samples with the same period form a window.
3. In each window a search starts from the sampled points and solves for the periodic orbit.
4. Each orbit is continued over the interval.
5. Parts of a window without a branch are sampled again on a finer grid.

## Settings that matter

- **`recon_steps`** decides which windows can be found. A window is found only if at least three samples lie in it
  (`window_min_support`). The default is 80 samples for the whole interval.
- **`periods`** or `max_period` limits the search. Long periods need longer orbits and more time.
- **`recon_precision`** is the distance up to which an orbit counts as closed. If it is too large, chaos produces false
  windows. `recon_calibration=:auto` derives it from orbits that are confirmed as periodic or chaotic.
- **`cache_file`**, a keyword of the function, stores the result for the next call. Delete the file after you edit your
  equations.

## Limits

The atlas finds orbits that attract sampled trajectories. An orbit that is unstable in the whole interval, or
that only other starting points reach, can be missed. An atlas without windows is therefore no proof of chaos.
To check that an interval is chaotic throughout, see [Robust chaos](robust-chaos.md).

All functions and settings are in the [reference](@ref api-atlas).
