# Performance

A sweep of a switching converter takes a fraction of a second, but the same sweep of a differential equation can take
several hundred times longer. This page shows how to shorten such computations and keep the results reliable.

## Use all threads

Start Julia with several threads:

```sh
julia --threads auto
```

Most functions then use all of them, while [`noise_regime`](@ref) runs mostly on one. A bifurcation diagram of the
Rössler system with 201 parameter values takes 8.7 s with one thread and 1.2 s with eight.

## Accuracy of a branch

[`continuation_branch`](@ref) computes the branch of a differential equation in two passes. The first pass follows the
branch with low accuracy. The second corrects each point to the accuracy `newton_tol` in
[`ContinuationConfig`](@ref), by default `1e-10`. The points do not depend on each other in the second pass, so it uses
all threads.

For the period-1 branches of three oscillators, two passes are faster than a single accurate pass:

| Oscillator | One pass | Two passes | Two passes, eight threads |
| :--- | ---: | ---: | ---: |
| Rössler | 0.21 s | 0.09 s | 0.04 s |
| Vilnius | 4.9 s | 2.9 s | 0.8 s |
| Simple Colpitts | 1.5 s | 0.4 s | 0.1 s |

Both methods give the same orbits. If the first pass fails on one side of the starting parameter value, that side is
repeated with full accuracy. To use one pass throughout, set `coarse_tol=0`.

The integration tolerances `reltol` and `abstol` are chosen to match `newton_tol`. Do not loosen them alone, because
Newton's method may then not reach `newton_tol`.

To locate the bifurcations on a branch, use [`map_special_points`](@ref). A fold is only as accurate as the steps of the
branch, so use a small `dsmax` near it.

## Choose a solver

| System | `solver` |
| :--- | :--- |
| not stiff | `Tsit5()`, the default of most functions |
| not sure | [`select_ode_solver`](@ref)`("auto")`, which switches when needed; the default of the tolerance, drift and noise functions |
| stiff: some parts react much faster than others | [`select_ode_solver`](@ref)`("rosenbrock23")` |
| not stiff, high accuracy | `Vern9()` from OrdinaryDiffEqVerner.jl |

`Vern9()` can save time at the default accuracy of a branch. With two passes on one thread, it shortens the Rössler
branch in the table above from 0.09 s to 0.04 s and the simple Colpitts branch from 0.4 s to 0.2 s. The Vilnius branch
does not become faster.

Rosenbrock23 is a low-order method and becomes slow at small tolerances. If [`map_special_points`](@ref) or
[`find_periodic_skeleton`](@ref) is slow with it, pass a larger `tol`, for example `1e-7`. The integration
tolerances then increase too, and the result becomes slightly less accurate.

## Start with a coarse search

- Begin with few parameter values and a small `max_period`. Refine only the interval that matters.
- Set a `divergence_cutoff` in bifurcation maps, basins and Lyapunov computations, so that diverging orbits end early.
- Use [`adaptive_bifurcation_map`](@ref) for a plane of two parameters. It refines only where the period changes.


!!! note "Stored results"
    [`continuation_atlas`](@ref), [`find_periodic_skeleton`](@ref) and [`robust_chaos_certificate`](@ref) can store
    results in a `cache_file`. A later call with the same inputs reads the result from the file. If an input has
    changed, the call computes a new result and replaces the file. A certificate stores only its atlas. Delete the
    file after you edit your equations, because some changes to them are not detected.

## Use a GPU

[`bifurcation_map`](@ref), [`lyapunov_field`](@ref) and [`basins_of_attraction`](@ref) can run on an NVIDIA GPU:

```julia
using DynamicsKit, CUDA

# settings: a BifurcationMapConfig
result = bifurcation_map(henon_map(), settings; backend=AutoBackend())
result.compute_backend    # :cuda, or :cpu if the GPU could not be used
```

A GPU pays off for large grids of a map. For a differential equation we tested only small grids, and there the CPU was
faster. These times compare an RTX 4090 with four CPU threads:

| Analysis | Grid | CPU | GPU | Speed-up |
| :--- | ---: | ---: | ---: | ---: |
| Lyapunov field, Hénon map | 512 × 512 | 0.48 s | 0.03 s | 15 |
| Basins, Hénon map | 512 × 512 | 0.16 s | 0.04 s | 4.2 |
| Bifurcation map, Hénon map | 512 × 512 | 0.11 s | 0.04 s | 2.5 |
| Bifurcation map, memristive diode bridge (differential equation) | 16 × 16 | 4.3 s | 6.9 s | 0.6 |
| Basins, memristive diode bridge (differential equation) | 16 × 16 | 1.5 s | 5.4 s | 0.3 |

The GPU found exactly the same periods as the CPU.

[`AutoBackend`](@ref) uses the CPU when the GPU cannot run the analysis. [`GPUBackend`](@ref)`(:cuda)` throws an error
that names the reason. The conditions are listed at [`ComputeBackend`](@ref).

AMD GPUs are supported through AMDGPU.jl but have not been tested on hardware. Apple GPUs cannot be used, because they
have no double precision. If a large grid of a differential equation runs out of GPU memory, set the environment
variable `DYNAMICSKIT_CUDA_HEAP_MB` above its default of 256.

## How the times were measured

All times except those in the GPU table are from an Apple M1 Pro with Julia 1.12. Time the second call in your own
tests, because the first one includes compilation. The branches were computed with one thread unless stated otherwise.
Scripts for your own comparisons are in
[`docs/benchmarks`](https://github.com/victor-ci/DynamicsKit.jl/tree/main/docs/benchmarks).
