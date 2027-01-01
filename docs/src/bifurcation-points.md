# Bifurcation points and their curves

A bifurcation point is a parameter value at which an orbit appears, disappears or changes its stability. The functions
on this page locate such points on a branch and follow them as a second parameter changes.

## Points on a branch

The fixed point of the Hénon map appears in a fold and later loses its stability in a period doubling:

```@example bifurcations
using DynamicsKit, Plots

sys = henon_map()
params = [0.3, 0.3]    # a, b
settings = ContinuationConfig(p_min=-0.5, p_max=1.5)
branch = continuation_branch(sys, settings, 1; initial_point=[0.9, 0.3], params)
for point in map_special_points(sys, branch, params; attach_normal_forms=true)
    println(rpad(point.kind, 5), " at a = ", round(point.param; digits=4),
            ", coefficient ", round(point.normal_form.coefficient; digits=3))
end
```

| `kind` | Name | What happens |
| :--- | :--- | :--- |
| `:fold` | fold (saddle-node) | two orbits meet and disappear |
| `:pd` | period doubling (flip) | the orbit loses its stability to one of twice the period, or meets an unstable one |
| `:ns` | Neimark-Sacker | motion with two independent frequencies, called quasiperiodic, begins around the orbit |

The printed coefficient tells what happens after the bifurcation. At a period doubling with a positive coefficient
(supercritical), a stable orbit of twice the period takes over smoothly if the other multipliers lie inside the unit
circle. With a negative coefficient (subcritical) there is no such orbit nearby, and the system jumps to another
attractor. For a Neimark-Sacker point the signs are reversed. For a fold the sign has no meaning, and a coefficient
different from zero confirms an ordinary fold. [`map_normal_form`](@ref) gives the definitions.

## Curves in two parameters

[`codim2_curve`](@ref) follows a bifurcation point while a second parameter changes. The name refers to the two free
parameters. The bifurcation itself has codimension one. The example computes the fold curve and the period-doubling
curve of the Hénon map:

```@example bifurcations
curve(kind) = codim2_curve(
    sys, Codim2Config(continuation=settings, bifurcation_kind=kind, fixed_params=params,
                      second_param_index=2, second_min=0.0, second_max=0.9,
                      second_steps=18, engine=:defining_system),
    1; initial_point=[0.9, 0.3])
fold, doubling = curve(:fold), curve(:pd)

plane = BifurcationMapConfig(a_min=-0.5, a_max=1.5, a_steps=200, a_index=1,
                             b_min=0.0, b_max=0.9, b_steps=120, b_index=2,
                             base_params=params, max_period=8, iterations=2000,
                             divergence_cutoff=100.0)
plot_codim2([fold, doubling]; base=bifurcation_map(sys, plane), title="",
            xlabel="a", ylabel="b")
savefig("bifurcations-henon.png"); nothing # hide
```

![Fold and period-doubling curves of the Hénon map over its period map](bifurcations-henon.png)

The stable fixed point exists between the two curves. The curves agree with the boundaries of the simulated map, and
here they can also be checked against the exact formulas ``a = -(1-b)^2/4`` and ``a = 3(1-b)^2/4``:

```@example bifurcations
fold_error = maximum(abs, fold.primary_values .+ (1 .- fold.secondary_values) .^ 2 ./ 4)
flip_error = maximum(abs, doubling.primary_values .-
                          3 .* (1 .- doubling.secondary_values) .^ 2 ./ 4)
println("largest error below 1e-9: ", max(fold_error, flip_error) < 1e-9)
```

## Two ways to compute a curve

| `engine` | Method | Use it |
| :--- | :--- | :--- |
| `:slice_tracking` | computes a branch for each value of the second parameter and joins the bifurcation points | for differential equations and as a first try |
| `:defining_system` | solves for the orbit and its bifurcation condition together and continues this solution | for accurate curves of maps, and for curves that turn back |

For a differential equation, `:defining_system` needs `ode_jacobian_method=:variational` in the continuation settings.

On a curve computed with `:defining_system`, [`codim2_special_points`](@ref) finds the points where two bifurcation
conditions hold at once (codimension two), for example a generalized flip, where a smooth period doubling becomes an
abrupt one.

## Settings that matter

- **`dsmax`.** A fold is found only to within one step of the branch. Two bifurcations within one step can be missed.
- **`tracking_tolerance`** applies to `:slice_tracking`. It limits how far a point may move from one value of the second
  parameter to the next. A smaller value prevents a jump to another curve, a larger one prevents gaps.
- **`converged`.** If it is `false` for a point that is not a fold, the [multiplier](reading-results.md#Multipliers)
  usually changes abruptly there. Look for a [border collision](nonsmooth.md) or a jump of the branch to another orbit.

## Limits

A point found here concerns one orbit. Chaos can begin or end without any bifurcation of this orbit. The coefficient
holds close to the point and does not tell how far the new orbit reaches.

The methods follow [Kuznetsov (2004)](https://doi.org/10.1007/978-1-4757-3978-7) and
[Govaerts et al. (2007)](https://doi.org/10.1137/060653858). All functions and settings are in the
[reference](@ref api-bifurcation-points).
