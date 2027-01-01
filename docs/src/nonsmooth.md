# Border collisions, grazing and sliding

Switching circuits obey different equations in different states, for example with a switch open or closed. When an orbit
reaches the boundary between two such regions, it can change abruptly, even straight from a stable orbit to chaos. The
[multipliers](reading-results.md#Multipliers), which tell whether an orbit is stable, give no warning of this. The
functions on this page therefore measure the distance to the boundary.

## A border collision

The smallest example is a map with two slopes. A [`SwitchingEvent`](@ref) tells the library where the boundary lies,
here at ``x = 0``:

```@example nonsmooth
using DynamicsKit, Plots, StaticArrays

border = SwitchingEvent("border", (x, p) -> x[1])
step(x, p) = SVector((x[1] < 0 ? 0.4 : -3.0) * x[1] + p[1])
sys = DiscreteMap(step, 1, [:mu], "Two slopes"; switching_events=[border])

settings = ContinuationConfig(p_min=-1.0, p_max=1.0)
branch = continuation_branch(sys, settings, 1; initial_point=[-0.8], params=[-0.5])
collision = only(border_collision_points(sys, branch, [-0.5]))
result = collision.classification
println(result.scenario, " at mu = ", round(collision.param; digits=6))
println("stable before: ", result.stable_L, ", after: ", result.stable_R)
```

Persistence means that the fixed point exists on both sides of the collision. In this example it is stable before and
unstable after. An orbit of twice the period, the companion cycle, appears at the collision. It is unstable too:

```@example nonsmooth
println("companion cycle stable: ", result.companion_stable)
```

A sweep shows what the system does instead:

```@example nonsmooth
sweep = BruteForceConfig(param_min=-1.0, param_max=1.0, param_steps=400,
                         fixed_params=[-0.5], iterations=340, transient=300)
plot_brute_force(brute_force_diagram(sys, sweep); title="", xlabel="mu", ylabel="x")
savefig("nonsmooth-border.png"); nothing # hide
```

![A border collision that leads straight from a stable fixed point to chaos](nonsmooth-border.png)

Chaos begins at the collision, and its range grows with ``\mu``.

## The possible outcomes

The classification compares the derivatives of the map on both sides of the boundary:

| `scenario` | What happens to the orbit |
| :--- | :--- |
| `:persistence` | it continues on the other side, stable or not |
| `:nonsmooth_fold` | it meets a second orbit, and both disappear |
| with `_with_companion_cycle` | an orbit of twice the period appears in addition |
| `:undetermined` | no answer; `status` gives the reason |

[`border_scenario_predict`](@ref) goes one step further. For a map with two variables it tells whether [robust
chaos](robust-chaos.md) can follow. For a map with one variable that jumps down at the boundary it gives the order in
which periods can appear. The known outcomes for a continuous map with one variable, such as the one above, are not
built in. [`border_scenario_verify`](@ref) tests a prediction with a sweep.

## Distance to the boundary

[`switching_event_diagnostics`](@ref) reports how close an orbit comes to a boundary:

```@example nonsmooth
boost = boost_converter()
params = [1.5, 10.0, 20.0, 0.0]
function settled(x; steps=500)
    for _ in 1:steps
        x = boost.f(x, params)
    end
    return x
end
distance = switching_event_diagnostics(boost, settled([15.0, 0.8]), params)
println("nearest boundary: ", distance["nearestEvent"])
println("relative distance: ", round(distance["minNormalizedDistance"]; digits=3))
```

The relative distance is the distance to the boundary divided by the `scale` of the event. Very close to the boundary,
multipliers, bifurcation points and Lyapunov exponents are unreliable, because they use derivatives, which change
abruptly at the boundary.

## Grazing and sliding of differential equations

In a differential equation an orbit can touch a boundary without crossing it. This is called grazing, and a small
change of a parameter then adds or removes a switching. [`filippov_grazing_points`](@ref) finds such points on an orbit,
and [`filippov_grazing_locus`](@ref) computes the parameter values at which grazing occurs.

An orbit can also be pushed onto the boundary from both sides and slide along it.
[`filippov_sliding_segments`](@ref) finds the parts of a boundary where this happens.

## Limits

- The classification of border collisions needs a map without a jump at the boundary. If the map jumps, the status is
  `:noncontinuous`.
- It describes the system close to the collision. Other attractors farther away are not covered.
- Your equations must contain the switching. The [`SwitchingEvent`](@ref) only tells the library where it happens.

The classification follows [Simpson (2016)](https://doi.org/10.1137/15M1006982), and the conditions for grazing and
sliding follow [di Bernardo et al. (2008)](https://doi.org/10.1007/978-1-84628-708-4). All functions and settings are in
the [reference](@ref api-nonsmooth).
