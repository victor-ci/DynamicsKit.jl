# Julia package usage

> The [documentation site](https://victor-ci.github.io/DynamicsKit.jl/dev/) is replacing this guide. Where the two
> differ, the reference on the site is correct.

The package API is designed around a small set of system types, configuration structs, result structs, and plotting/I/O helpers.

```julia
using DynamicsKit
```

## Core types

| Type              | Purpose                                                                                       |
|-------------------|-----------------------------------------------------------------------------------------------|
| `DiscreteMap`     | Iterated map `x[n+1] = f(x[n], p)`. Map functions should return `SVector`s.                   |
| `ContinuousODE`   | In-place ODE `f!(du, u, p, t)` plus a `PoincareSection`.                                      |
| `PoincareSection` | Event section, crossing direction, projected coordinates, and optional full-state template.   |
| `SwitchingEvent`  | Optional guard metadata for border-collision, saturation, grazing, or other nonsmooth events. |

Built-in constructors are listed in [`systems-catalog.md`](systems-catalog.md).

## Brute-force diagram

A brute-force diagram sweeps one parameter and records post-transient attractor samples.

```julia
using DynamicsKit

sys = henon_map()

bf = brute_force_diagram(sys, BruteForceConfig(
    param_min=0.0,
    param_max=1.4,
    param_steps=400,
    iterations=600,
    transient=400,
    param_index=1,
    fixed_params=[1.0, 0.3],
))

plot_brute_force(bf)
```

`fixed_params` is the full parameter vector; the swept parameter overwrites `fixed_params[param_index]`. Entries that are `NaN` or missing at the end of the vector are taken from the `default_params` of the system. An error names the parameters that have no default either.

## Lyapunov diagram

Largest-Lyapunov sweeps reuse the same parameter-injection pattern as brute-force diagrams, but store one exponent per parameter sample instead of an attractor cloud.

```julia
lyap = lyapunov_diagram(henon_map(), LyapunovConfig(
    param_min=0.9,
    param_max=1.3,
    param_steps=120,
    iterations=120,
    transient=40,
    param_index=1,
    fixed_params=[1.0, 0.3],
))

plot_lyapunov_diagram(lyap)
```

`LyapunovDiagramResult` stores the sampled parameter grid, exponent vector, per-sample classification labels, estimator-status labels, and sample counts.

## Lyapunov spectrum

For the full spectrum at one operating point (not a sweep), `lyapunov_spectrum(sys, LyapunovSpectrumConfig(...))` evolves an orthonormal tangent frame with the Benettin/QR method: discrete maps use the map's AD Jacobian per iteration, continuous flows integrate the first variational equation `dQ/dt = J(u) Q` and reorthonormalize every `renorm_dt` of flow time.

```julia
spectrum = lyapunov_spectrum(rossler_oscillator(), LyapunovSpectrumConfig(
    transient=200,
    steps=2000,
    renorm_dt=0.5,
); params=[0.2, 0.2, 5.7])

spectrum.exponents        # ordered largest → smallest, e.g. (+, 0, −) for chaotic Rössler
plot_lyapunov_spectrum(spectrum)
```

`LyapunovSpectrumResult` carries the ordered `exponents`, a `convergence` matrix of the running finite-time estimates (one row per accumulated interval, one column per exponent), the `estimation_status`, and `total_time`. Set `k` to track only the leading exponents. Two built-in sanity checks: the exponents sum to the mean log volume-change rate — `log|det J|` for maps, and the long-time average of the flow's divergence (the time-averaged trace of `J(u(t))` along the trajectory) for ODEs — and a bounded non-equilibrium flow always shows one numerically zero exponent.

## DynamicalSystems.jl systems

With `DynamicalSystemsBase` loaded, `to_dynamicalsystem` turns a DynamicsKit system into the equivalent DynamicalSystems.jl system, so ChaosTools, Attractors and the other packages of that ecosystem run on DynamicsKit models.

```julia
using DynamicsKit, DynamicalSystemsBase, ChaosTools

henon = to_dynamicalsystem(henon_map(); params=[1.4, 0.3], initial_state=[0.1, 0.1])  # DeterministicIteratedMap
lyapunovspectrum(henon, 10_000)

flow = to_dynamicalsystem(rossler_oscillator())                    # CoupledODEs
pmap = to_dynamicalsystem(rossler_oscillator(); poincare=true)     # PoincareMap on the system's section
```

For a `ContinuousODE`, the keywords `solver`, `reltol` and `abstol` set the integrator (Tsit5 at `1e-9` by default). `poincare=true` needs a section with a `constant_normal`, an affine condition and direction `:up` or `:down`; other sections raise an `ArgumentError`. The root-finding tolerance of the `PoincareMap` defaults to `1e-12` (`rootkw`), because with the DynamicalSystemsBase default of `1e-6` the crossings are located only to about `1e-4`.

## Lyapunov field

For a direct 2D exponent sweep, call `lyapunov_field(sys, config)` with the same parameter-plane axes you would use for a 2D map. This path skips period classification entirely and computes the Lyapunov field directly from the fixed initial condition at each cell. For continuous systems, `BifurcationMapConfig.min_crossing_time` controls the minimum accepted separation between Poincare crossings and therefore participates in both the run semantics and cache identity.

For `sys::ContinuousODE`, the default method (`:auto`, resolved through `BifurcationMapConfig.lyapunov_method`) is the **variational** estimator: each cell integrates one augmented trajectory `[u; v]` through the first variational equation, applies the **return-time correction** `v ← v - f · (n'v)/(n'f)` at each accepted Poincaré section return to project out the along-flow neutral exponent, then normalizes by the accumulated physical flow time. This gives the **largest transverse Lyapunov exponent**, directly comparable to `lyapunov_spectrum`'s leading transverse exponent. The legacy **two-trajectory** Benettin method (`:two_trajectory`) remains public and accessible via `lyapunov_method=:two_trajectory` in `BifurcationMapConfig`; it is a cheap screen but does not time-normalize exponents and can give misleading results with low iteration counts.

```julia
field = lyapunov_field(memristive_diode_bridge(), BifurcationMapConfig(
    a_min=0.001,
    a_max=0.08,
    a_steps=119,
    b_min=0.02,
    b_max=0.08,
    b_steps=89,
    a_index=1,
    b_index=3,
    base_params=[0.001, 6.02e-6, 0.02],
    lyapunov_iterations=220,
    lyapunov_transient=120,
    lyapunov_perturbation=1e-8,
    divergence_cutoff=1e6,
); initial_point=[0.0, -0.01, 0.0])

plot_lyapunov_field(field)
```

`lyapunov_field(result::BifurcationMapResult)` still works for combined map+field runs that were computed via `bifurcation_map(..., lyapunov_enabled=true)`. Use the direct `lyapunov_field(sys, config)` method when you want the exponent field itself as the primary artifact and want to avoid paying for a full period map first.

The `LyapunovFieldResult` carries a `lyapunov_method` field (`:variational` or
`:two_trajectory`), a `normalization` field (`:flow_time`, `:per_return`, or
`:per_iteration`), and a `compute_backend` field (`:cpu`, `:_ka_cpu_test`, `:cuda`, …)
for provenance. These fields survive serialization and deserialization round-trips;
older serialized results without explicit method/normalization metadata deserialize as
`:two_trajectory` and `:unspecified`.

The `BifurcationMapConfig` field `lyapunov_method` defaults to `:auto`; for `ContinuousODE` this resolves to `:variational`. For `DiscreteMap` it resolves to `:variational` as well whenever the map function accepts dual numbers: each cell then propagates a unit tangent vector through the forward-mode Jacobian of the map and averages the log-stretch per iteration. On a piecewise-smooth map that Jacobian belongs to the branch the orbit point lies on, so no perturbed partner orbit can straddle a switching border. A map written against concrete `Float64` buffers cannot carry dual numbers and falls back to `:two_trajectory`; asking for `:variational` on such a map throws. The method is resolved once per analysis, at the first cell, so every cell and backend runs the same one, and `LyapunovFieldResult.lyapunov_method` records it. `LyapunovConfig` has the same choice under `method`, and robust-chaos certificates record the method in their Lyapunov item. Pass `lyapunov_method=:two_trajectory` explicitly to use the cheap-screen estimator.

**Changed default for discrete maps.** Until this release `:auto` meant `:two_trajectory` for a `DiscreteMap`. It now means the tangent map wherever the map allows it, so the exponents returned by `lyapunov_diagram`, `lyapunov_field`, `bifurcation_map(...; lyapunov_enabled=true)`, both robust-chaos certificates, chaos-source design, and `border_scenario_verify` change for such maps. The recorded method changes with them: `lyapunov_method` reads `:variational`, and the map diagnostics report `"variational_discrete_map"`. Two numerical differences follow. A strongly contracting map that the two-trajectory estimator reported as `:collapsed` now returns a finite negative exponent. Where the forward-mode derivative is not finite on an orbit point, as at the wrap point of `mod`, that step falls back to a finite-difference directional derivative. Pass `lyapunov_method=:two_trajectory` (or `method=:two_trajectory` in `LyapunovConfig`) to reproduce earlier results.

**Limitation.** The tangent map is exact only when forward-mode differentiation of the map function is exact. A map that computes an internal quantity iteratively, such as a switching instant found by bisection or Newton iteration inside the map, accepts dual numbers but does not propagate the derivative through the iteration, so the Jacobian it returns drops that dependence. `:auto` guards against this with a short comparison against the two-trajectory estimator at the first cell and falls back when the two disagree by more than 1%; an explicit `:variational` skips that check. A map that accepts dual numbers at the probe point but not on another branch fails during the sweep; pass `:two_trajectory` for such maps. The `bifurcation_map(sys::ContinuousODE, ..., lyapunov_enabled=true)` path always uses two-trajectory (shared ensemble integration makes variational duplication expensive).

## Robust-chaos certificate

`robust_chaos_certificate` combines three independently limited evidence layers over one
parameter interval: a largest-Lyapunov sweep, continuation-atlas recovery of stable
low-period windows, and a basin census at one representative operating point. A basin
seed with no detected low period counts as chaotic only when a separate finite-time
Lyapunov estimate is resolved and positive.

```julia
sys = henon_map()
lyap = LyapunovConfig(
    param_min=1.1, param_max=1.2, param_steps=80,
    param_index=1, fixed_params=[1.15, 0.3],
    transient=300, iterations=500,
)
atlas = AtlasConfig(
    periods=collect(1:8),
    brute_force=BruteForceConfig(
        param_min=1.1, param_max=1.2, param_steps=120,
        param_index=1, fixed_params=[1.15, 0.3],
        transient=300, iterations=500,
    ),
    continuation=ContinuationConfig(
        p_min=1.1, p_max=1.2, param_index=1,
        ds=0.001, dsmax=0.005,
    ),
)
basins = BasinsConfig(
    bif_param=1.15, param_index=1, fixed_params=[1.15, 0.3],
    x_min=-1.5, x_max=1.5, y_min=-0.5, y_max=0.5,
    x_steps=30, y_steps=30, max_period=8, iterations=600,
)

certificate = robust_chaos_certificate(
    sys,
    RobustChaosConfig(lyapunov=lyap, atlas=atlas, basins=basins);
    initial_point=[0.1, 0.1],
)
certificate.overall_verdict  # :certified, :fragile, or :inconclusive
certificate.certificate_items
```

When an audit or visualization needs the exact supporting results, call
`robust_chaos_evidence` with the same arguments:

```julia
evidence = robust_chaos_evidence(
    sys,
    RobustChaosConfig(lyapunov=lyap, atlas=atlas, basins=basins);
    initial_point=[0.1, 0.1],
)
evidence.certificate.overall_verdict
evidence.lyapunov
evidence.atlas
evidence.basins
evidence.basin_classifications
```

`basin_classifications` is the final per-seed certificate decision and is not
the same as `evidence.basins.periodicity`: undetected-period seeds have been
classified further as chaotic, non-chaotic, or unresolved by finite-time
Lyapunov estimation.

### Source-result reuse (optional)

If you have already computed a Lyapunov diagram or atlas with identical
system/parameter settings, pass it as a keyword to skip that layer's sweep:

```julia
# Pre-compute the atlas independently (e.g., from an earlier interactive session).
existing_atlas = continuation_atlas(sys, atlas; initial_point=[0.1, 0.1])

# The certificate reuses the atlas result; only the Lyapunov and basin layers run fresh.
certificate = robust_chaos_certificate(
    sys,
    RobustChaosConfig(lyapunov=lyap, atlas=atlas, basins=basins);
    atlas_result=existing_atlas,
    initial_point=[0.1, 0.1],
)
```

Available keywords: `lyapunov_result::LyapunovDiagramResult` and
`atlas_result::AtlasResult`. Each is validated before use; an `ArgumentError` is thrown on
system-name mismatch, interval/grid mismatch, or missing period coverage.
Validation uses floating-point representation tolerance only (tight, ~8 ULP), not scientific
tolerance, so scientifically different values are always rejected.

**Bounded responsibility:** atlas reuse requires exact interval endpoint match — zoomed
subinterval certificates rerun the atlas until subset coverage accounting exists. Brute-force
and continuation sources cannot replace the full atlas reconnaissance, so no reuse is offered
for those. Basin results are not accepted for reuse because `BasinsResult` does not yet retain
enough parameter-injection metadata to prove that a supplied grid represents the same physical
slice; the basin layer therefore always runs from `config.basins`.

`:certified` means all three layers passed their configured thresholds. `:fragile`
means at least one layer found contrary evidence; `:inconclusive` means the available
coverage could not support either conclusion. The claim is always bounded to the
sampled interval, atlas period ceiling and search effort, basin grid, finite-time
Lyapunov settings, and selected initial conditions. It is not a mathematical proof
that no stable orbit exists outside those limits. Use
`serialize_robust_chaos_certificate` and
`deserialize_robust_chaos_certificate` for the compact versioned summary, or
`serialize_robust_chaos_evidence` and `deserialize_robust_chaos_evidence` for
the complete versioned evidence bundle.

### Two-parameter region certificates

`robust_chaos_region_certificate` lifts the same conservative evidence pattern to
an operating plane. It uses an adaptive bifurcation map to propose connected
aperiodic/high-period candidate regions, checks each region against a direct
2D Lyapunov field, runs deterministic atlas slices through the interior, evaluates
basin censuses at deterministic knots, and attaches a finite-grid boundary margin
from `regime_boundary_distances`.

```julia
plane = BifurcationMapConfig(
    a_min=1.1, a_max=1.3, a_steps=30,
    b_min=0.2, b_max=0.4, b_steps=30,
    a_index=1, b_index=2,
    base_params=[1.2, 0.3],
    max_period=8, iterations=600,
    lyapunov_iterations=400,
)

region_result = robust_chaos_region_certificate(
    henon_map(),
    RobustChaosRegionConfig(
        map=plane,
        adaptive=AdaptiveMapConfig(total_budget=3000, max_depth=3),
        lyapunov_field=plane,
        atlas=AtlasConfig(
            periods=collect(1:8),
            brute_force=BruteForceConfig(
                param_min=1.1, param_max=1.3, param_index=1,
                fixed_params=[1.2, 0.3], param_steps=80,
            ),
            continuation=ContinuationConfig(
                p_min=1.1, p_max=1.3, param_index=1,
                ds=0.002, dsmax=0.01,
            ),
        ),
        basins=BasinsConfig(
            bif_param=1.2, param_index=1, fixed_params=[1.2, 0.3],
            x_min=-1.5, x_max=1.5, y_min=-0.5, y_max=0.5,
            x_steps=20, y_steps=20, max_period=8, iterations=600,
        ),
    );
    initial_point=[0.1, 0.1],
)

certified = filter(r -> r.verdict == :certified, region_result.regions)
```

Each `RobustChaosRegion` records its parameter bounds, area, finest checked
quadtree depth, Lyapunov/atlas/basin verdicts, conservative score, boundary
margin, edge-censoring flag, and named counter-evidence. `:certified` is bounded
to the adaptive-map scale, Lyapunov grid, atlas slice count and period ceiling,
basin knots, and finite-grid boundary convention. Use
`serialize_robust_chaos_region_result` /
`deserialize_robust_chaos_region_result` for the versioned summary.

## Chaos-source inverse design

`design_chaos_source` searches design-component parameter space for
configurations that satisfy a target robust-chaos specification. Given a system,
a `RobustChaosConfig` describing the desired operating band, bounded design
variable ranges, and signal quality thresholds, it runs a deterministic
coarse-to-fine Cartesian grid search. Every candidate is evaluated with
`robust_chaos_certificate`; a representative orbit is then used to compute
peak-to-peak amplitude and Wiener spectral flatness.

```julia
sys = vilnius_oscillator()
lyap = LyapunovConfig(
    param_min=0.20, param_max=0.50, param_steps=40,
    param_index=1, fixed_params=[0.3, 30.0, 0.07],
    transient=500, iterations=800,
)
atlas = AtlasConfig(
    periods=collect(1:6),
    brute_force=BruteForceConfig(
        param_min=0.20, param_max=0.50, param_steps=60,
        param_index=1, fixed_params=[0.3, 30.0, 0.07],
        transient=500, iterations=800,
    ),
    continuation=ContinuationConfig(
        p_min=0.18, p_max=0.52, param_index=1,
        ds=0.001, dsmax=0.005,
    ),
)
basins = BasinsConfig(
    bif_param=0.35, param_index=1, fixed_params=[0.35, 30.0, 0.07],
    x_min=-30.0, x_max=30.0, y_min=15.0, y_max=30.0,
    x_steps=20, y_steps=20, x_index=1, y_index=3,
    ic_template=[0.0, 0.0, 0.0], max_period=6, iterations=800,
)
rc_cfg = RobustChaosConfig(lyapunov=lyap, atlas=atlas, basins=basins)

# Search the Vilnius time-scale component epsilon while certifying an a-band.
design_cfg = ChaosDesignConfig(
    operating_config=rc_cfg,
    variables=[ChaosDesignVariable(:ε, 3, 0.05, 0.25)],
    target=ChaosDesignTarget(
        min_amplitude=20.0, max_amplitude=80.0,
        min_spectral_flatness=0.10,
        min_robustness_score=0.6,
    ),
    signal=ChaosDesignSignalConfig(state_index=1),
    samples_per_axis=5,
    refinement_levels=2,
    survivors_per_level=3,
    max_evaluations=30,
)

result = design_chaos_source(sys, design_cfg; initial_point=[0.1, 0.1, 0.0])
result.best_candidate          # best ChaosDesignCandidate, or nothing
result.n_feasible              # number meeting all thresholds
result.ranked_candidates       # feasible first, then descending objective
chaos_design_summary(result)   # plain Dict for display/logging
```

Each `ChaosDesignCandidate` holds the full `RobustChaosCertificate` summary,
signal status (`:ok`, `:diverged`, or `:insufficient_samples`),
peak-to-peak amplitude, spectral flatness, component scores, and a `feasible`
flag that is true only when the certificate is `:certified`, robustness meets
the configured floor, amplitude is in range, spectral flatness meets the floor,
and the signal resolved without divergence.

`spectral_flatness(power)` is also available directly: it computes the standard
Wiener metric (geometric mean / arithmetic mean of non-DC power bins), returning
values in [0, 1] with 1 indicating a perfectly flat spectrum.

Serialization uses `serialize_chaos_design_result` /
`deserialize_chaos_design_result` (versioned, plain-Dict format compatible with
JSON serialization). Heavy evidence arrays are not stored; each candidate
retains only its `RobustChaosCertificate` summary.

## Continuation branch

Continuation traces periodic solutions with pseudo-arclength continuation.

```julia
branch = continuation_branch(
    henon_map(),
    ContinuationConfig(
        p_min=0.0,
        p_max=1.4,
        ds=0.01,
        dsmax=0.05,
        max_steps=1000,
        detect_bifurcation=3,
    );
    initial_point=[0.63, 0.19],
    params=[1.0, 0.3],
)

plot_branches([branch])
```

Higher-period branches use the period argument:

```julia
p2 = continuation_branch(
    henon_map(),
    ContinuationConfig(p_min=0.0, p_max=1.4, ds=0.01, dsmax=0.05),
    2;
    initial_point=[0.5, 0.1],
    params=[1.0, 0.3],
    trim_to_minimal_period=true,
)
```

`trim_to_minimal_period=true` removes lower-period aliases from period-N continuation output.

## Collocation periodic-orbit continuation

For continuous-time systems, `continuation_orbit_collocation` continues the whole
time-parameterized orbit and its period as a boundary-value problem (orthogonal
collocation), instead of a fixed point of the Poincaré return map. Return-map shooting
(`continuation_branch`) stays the default; collocation is an alternative for
ill-conditioned return-map problems and for cross-validating the shooting branches.

```julia
res = continuation_orbit_collocation(
    vilnius_oscillator(),
    CollocationConfig(
        continuation = ContinuationConfig(p_min=0.15, p_max=0.45, ds=0.01, dsmax=0.02,
                                          param_index=1),
        ntst = 40, m = 4,
    );
    period = 1,
    params = [0.25, 30.0, 0.2],
    initial_point = [0.0, 0.1, 0.0],
)

mu = orbit_branch_parameters(res)
T  = orbit_branch_periods(res)                 # flow period of each orbit
A  = orbit_branch_amplitude(res; state_index=1)
t, states = orbit_branch_orbit(res, 1)         # decode one orbit (dim × L)
stable, multipliers = orbit_branch_stability(res, vilnius_oscillator(), 1)
```

The collocation continuation ignores the return-map-specific `ContinuationConfig` fields
(`detect_bifurcation`, `ode_jacobian_method`, `save_sol_every_step`, `detect_fold`); its
Jacobian comes from BifurcationKit's collocation discretization. `ode_jacobian_method`
only affects the *stability* accessors — `orbit_branch_multipliers`/`orbit_branch_stability`
take it as a keyword (default `:variational`) for the return-map monodromy.
`OrbitBranchResult` stores the periodic-orbit `ContResult` and the collocation problem.
Stability comes from the return-map monodromy (the nontrivial Floquet multipliers) via
the same variational machinery as the shooting branches, not BifurcationKit's
collocation-Floquet eigenvalues (whose largest-magnitude entries are spurious
discretization modes). On the analytic radial oscillator the recovered period, amplitude,
and multiplier match the closed-form limit cycle and the shooting return-map multiplier;
on the stiff memristive diode bridge the collocation branch — which return-map shooting's
automatic seeder does not converge on — agrees with an independent shooting Newton solve
to ~1e-4 in both the fixed point and the multipliers.

## Connecting-orbit continuation (homoclinic / heteroclinic / saddle-cycle / cycle-to-cycle)

`homoclinic_orbit_continuation`, `heteroclinic_orbit_continuation`, and
`saddle_cycle_homoclinic_continuation` continue connecting orbits with a
projection boundary-value solver. Everything — the typed configuration, the
numerics, the normalized result, event labels, provenance, and versioned
serialization — lives inside DynamicsKit; there is no optional plugin and no
external package to install. `connecting_orbit_continuation` is the generalized
entry point.

### Numerical formulation

The truncated orbit is discretized on a uniform trapezoidal mesh of `n_mesh`
intervals in rescaled time. Located parameter values therefore carry a second-order
error in the mesh spacing `h = truncation_time / (n_mesh - 1)`: choose `n_mesh` so
that `h` resolves the connection's own transition width, not merely the truncation
window, and refine it to check a located locus rather than relying on the corrector
residual, which measures how well the discrete system was solved and not how close
the discretization is to the continuous problem. Note also that the residual is an
unnormalised norm over the packed unknowns, so an accepted `newton_tol` has to grow
with the mesh. The unknown vector packs the mesh states, the source saddle (and, for
a heteroclinic connection, the target saddle), the truncation time, and the two
continuation parameters:

```
z = [ vec(U) ; xs ; (xt) ; T ; α ; β ]
```

The residual combines the trapezoidal ODE conditions
`U_{i+1} − U_i − (T/2M)(f(U_i,p) + f(U_{i+1},p))`, the saddle equation(s)
`f(xs,p) = 0`, projection boundary conditions that force the start endpoint into
the unstable subspace and the end endpoint into the stable subspace of the
saddle(s), and two distance conditions pinning the endpoints at their
seed-derived offsets. The stable/unstable projectors are computed with a real
Schur decomposition, frozen to `Float64`, and refreshed from the current iterate
between Newton steps (`eigen`/`schur` cannot be differentiated through
`ForwardDiff.Dual` matrices). The corrector is a line-searched Gauss-Newton
primary path with a damped Levenberg-Marquardt / pseudo-inverse fallback; the
path taken (`:newton` or `:fallback`) is recorded per locus sample, and the
curve is traced by pseudo-arclength continuation. The geometry is validated up
front: a connecting curve must leave exactly one free direction
(`k = Nz − Nm = 1`), so incompatible manifold dimensions are rejected with an
explicit error rather than silently mis-solved.

```julia
using DynamicsKit

result = homoclinic_orbit_continuation(
    sys,
    ConnectingOrbitConfig(
        continuation=ContinuationConfig(p_min=-1.6, p_max=-0.6, param_index=1, ds=0.05),
        n_mesh=80,
        test_inclination_flip=true,
        bothside=true,
    );
    primary_param_index=2,
    orbit_guess=seed_states,        # dim × K matrix or callable τ∈[0,1] -> state
    saddle_guess=[1.0, 0.0],
    truncation_time=24.0,
)

result.primary_values      # the free parameter solved to stay on the connection
result.secondary_values    # the parameter marched along the locus
result.residuals           # converged BVP residual norm at each sample
result.corrector_paths     # :newton or :fallback per sample
result.special_points      # typed test-function events
orbit = homoclinic_orbit(result, result.orbits[1].branch_index)
wire = serialize_homoclinic_branch_result(result)
```

The secondary parameter (`continuation.param_index`) is the one marched along the
curve; the `primary_param_index` is the second free parameter that adjusts to
keep the connection closed. A seed can come from an explicit orbit/saddle guess
or from the long-period endpoint of an `OrbitBranchResult`
(`homoclinic_orbit_continuation(sys, source, config)`).

Heteroclinic connections take distinct source and target saddle guesses:

```julia
result = heteroclinic_orbit_continuation(
    sys, ConnectingOrbitConfig(continuation=cont, kind=:heteroclinic, n_mesh=80);
    primary_param_index=1, source_saddle=[1.0, 0.0], target_saddle=[0.0, 0.0],
    orbit_guess=front_states, truncation_time=32.0,
)
```

For a homoclinic seed, `saddle_guess` may be omitted; the solver then starts its
saddle correction from the slowest sampled state of `orbit_guess`.

Homoclinic connections to a saddle periodic orbit take one period of cycle
samples. The monodromy matrix is built from the variational equation with the
same trapezoidal rule as the corrector, its Floquet multipliers classify the
stable/unstable/center (trivial) subspaces, the geometry is validated (the cycle
must be a genuine saddle with a single trivial multiplier), and the truncated
orbit's endpoints are pinned to the Floquet subspaces at a reference
cross-section:

```julia
result = saddle_cycle_homoclinic_continuation(
    sys, ConnectingOrbitConfig(continuation=cont, kind=:saddle_cycle, n_mesh=60);
    cycle_states=one_period_samples, cycle_period=Tc,
    orbit_guess=seed_states, truncation_time=16.0,
)
result.diagnostics["floquet_multipliers_re"]   # Floquet data recorded as provenance
```

Saddle-cycle to saddle-cycle connections use the same projection idea but solve
the source cycle mesh, target cycle mesh, and connecting mesh together. The cycle
phases are not pinned by the caller: the endpoint projection conditions select
the source/target phases, and a single integral phase condition on the connecting
orbit removes the global time-shift degeneracy. In two free parameters the
geometry must leave exactly one free direction; incompatible Floquet dimensions,
non-hyperbolic cycles, and attracting-only targets are rejected before tracing.
When an explicit connecting trajectory is not available,
`cycle_connection_seed` samples source-cycle phases and unstable Floquet launch
directions, integrates candidate trajectories forward, and returns the segment
that approaches the target cycle most closely. Passing no `orbit_guess` to
`cycle_connection_continuation` runs this discovery step automatically and
records the selected phases/distance in `result.diagnostics["seed_discovery"]`.

```julia
seed = cycle_connection_seed(
    sys;
    source_cycle_states=source_cycle, source_cycle_period=Ts,
    target_cycle_states=target_cycle, target_cycle_period=Tt,
    seed_config=CycleConnectionSeedConfig(max_time=40.0, distance_tolerance=1e-2),
)

result = cycle_connection_continuation(
    sys, ConnectingOrbitConfig(continuation=cont, kind=:cycle_connection, n_mesh=80);
    primary_param_index=1,
    source_cycle_states=source_cycle, source_cycle_period=Ts,
    target_cycle_states=target_cycle, target_cycle_period=Tt,
    seed_config=CycleConnectionSeedConfig(max_time=40.0, distance_tolerance=1e-2),
)
result.connection_kind == :cycle_connection
result.diagnostics["phase"]   # phase-condition provenance
```

### Test functions and flip classification

At each locus sample the saddle spectrum yields the standard HomCont eigenvalue
test functions (`:nns` neutral saddle, `:sh` Shilnikov, `:bt` Bogdanov-Takens,
`:nsf`/`:nff` neutral saddle-focus/focus-focus, and related codes). For
homoclinic connections with a rich enough spectrum, real adjoint / variational
transport of the leading unstable direction along the orbit — compared against
the weak stable left eigenvector — gives the inclination-flip test functions
(`:ifs`, `:ifu`); the orbit-flip functions (`:ofs`, `:ofu`) come from the
alignment of the endpoint approach with the strong stable/unstable direction.
Inclination-flip functions require at least two eigenvalues on the relevant side
to separate weak and strong directions; when the spectrum cannot support the
test it is reported `:unavailable` (with a `NaN` value) rather than fabricated,
and complex (focus) spectra are reported `:degenerate`. Sign crossings of the
available functions become typed `HomoclinicSpecialPoint`s carrying a `status`
and a bounded `quality` derived from how cleanly the function crossed zero.

`HomoclinicBranchResult` stores the full two-parameter locus, source and target
saddle coordinates, return-time and boundary-distance columns, the test-function
columns and their per-sample `test_statuses`, typed special points, per-sample
residuals and corrector paths, the
`connection_kind` (`:homoclinic`, `:heteroclinic`, `:saddle_cycle`, or
`:cycle_connection`),
free-form `diagnostics` provenance, and a bounded subset of normalized
trajectories. Serialization is versioned: `serialize_homoclinic_branch_result`
writes `homoclinic-branch-v1`, and `deserialize_homoclinic_branch_result`
validates and restores that format.

### Validation and scope

The formulation is validated against analytic fixtures. The equilibrium
homoclinic of `ẋ = y, ẏ = β1 + x² + β2·y` (exact loop `x = 1 − 3 sech²(t/√2)` at
β1 = −1, locus β2 = 0) is recovered with a converged BVP residual below `1e-7`,
the solved parameter staying on β2 = 0 to `1e-6`, and the saddle tracked at
`(√(−β1), 0)`. The Nagumo heteroclinic front follows the exact wave-speed law
`c = (1 − 2a)/√2` to better than `5e-3` along the continued locus. The adjoint
transport matches the analytic fundamental matrix `exp(AT)` to `1e-4` on a linear
field, and the saddle-cycle monodromy reproduces the analytic Floquet multipliers
`{1, e^{-2T}, e^{λT}}` to `1e-2`.

Scope and limitations: the two-parameter continuation traces codimension-one
connecting curves (`k = 1`); higher-codimension geometries are rejected
explicitly. The saddle-cycle solver owns the monodromy/Floquet numerics, strict
geometry validation, and a single phase-pinned projection correction with the
Floquet data recorded in `diagnostics`. Automatic seed discovery and full
two-parameter continuation for cycle-to-cycle connections (`:cycle_connection`)
are implemented via `cycle_connection_seed`/`cycle_connection_continuation`;
however, `:cycle_connection` results do not yet populate HomCont test functions,
`test_statuses`, or `special_points` — those remain `:homoclinic`/`:heteroclinic`/
`:saddle_cycle`-only. Inclination-flip test functions are computed and classified
where the spectrum supports them and reported unavailable otherwise; they are not
forced to produce a number when the geometry is degenerate.

## Branch diagnostics

Use diagnostics to inspect numerical trustworthiness and stability:

```julia
diag = continuation_branch_diagnostics(
    henon_map(),
    branch,
    [1.0, 0.3];
    max_points=100,
    include_residuals=true,
    include_multipliers=true,
    include_switching_events=true,
)

diag["maxResidualNorm"]
diag["maxMultiplierModulus"]
diag["stabilityFlags"]
```

For ODE branches, `ContinuationConfig(ode_jacobian_method=:variational, ...)` requests variational-equation monodromy where available; `:finite_difference` remains the fallback.

## Branch classification (families and basins)

Two conservative, geometry-based classifiers label continuation branches from their sampled Poincaré-orbit geometry. Both return one record per input branch, in the same order as `branches`.

`branch_family_assignments(sys, branches; kwargs...) -> Vector{BranchFamilyAssignment}` groups branches that trace the same attractor family. Branches are only compared when they share the same minimal period (`same_period_only=true`), so a period-doubled child is never silently merged with its parent unless a caller opts in. Tuning knobs: `sample_count`, `min_overlap_fraction`, `distance_tolerance`, the parameter context (`params`, `linked_param_indices`), and the ODE orbit-sampling controls (`solver`, `reltol`, `abstol`, `tmax`, `min_crossing_time`).

```julia
branches = [
    continuation_branch(henon_map(), ContinuationConfig(p_min=0.0, p_max=1.4);
                        initial_point=[0.63, 0.19], params=[1.0, 0.3]),
    continuation_branch(henon_map(), ContinuationConfig(p_min=0.0, p_max=1.4), 2;
                        initial_point=[0.5, 0.1], params=[1.0, 0.3]),
]

fams = branch_family_assignments(henon_map(), branches; params=[1.0, 0.3])
fams[1].family_id        # e.g. "family-1"
fams[1].confidence
```

Each `BranchFamilyAssignment` carries `branch_index`, `family_index`, `family_id`, `family_label`, `confidence`, and a `diagnostics` dict (`period`, `paramMin`, `paramMax`, `sampleCount`, ...).

`branch_basin_assignments(sys, branches, brute_force; kwargs...) -> Vector{BranchBasinAssignment}` classifies each branch as `observed` or `unobserved` against the attractor cloud reached by a supplied `BruteForceResult` — i.e. whether the branch's sampled orbits appear in what that brute-force seed actually visited. It does **not** enumerate every basin of the system.

```julia
bf  = brute_force_diagram(henon_map(),
                          BruteForceConfig(param_min=0.0, param_max=1.4, param_steps=400))
bas = branch_basin_assignments(henon_map(), branches, bf; params=[1.0, 0.3])
bas[1].observed          # true if this branch matches the seed's observed attractor
```

Each `BranchBasinAssignment` carries `branch_index`, `basin_index`, `basin_id` (`"observed"`/`"unobserved"`), `basin_label`, `observed::Bool`, `confidence`, and a `diagnostics` dict (`medianDistance`, `matchedSampleCount`, `paramTolerance`, ...).

## Branch reachability (multistability-aware continuation)

`branch_reachability(sys::DiscreteMap, branches, BranchReachabilityConfig(...); basins_crosscheck=nothing, log=nothing) -> BranchReachabilityResult` reports, per parameter knot, the basin fraction that actually reaches each coexisting branch. It runs a basin initial-condition census at each knot and assigns every seed's terminal periodic orbit to a *stable* branch identity by period-gated, phase-invariant cycle geometry — two same-period branches are separated by geometry, never by period alone, and no period group is plurality-assigned as a block.

```julia
# Bistable cubic map: stable fixed points (±1, 0), unstable origin, x = 0 basin boundary.
cubic = DiscreteMap((x, p) -> SVector(1.5x[1] - 0.5x[1]^3, 0.5x[2]), 2, [:p], "CubicBistable")

plus  = continuation_branch(cubic, ContinuationConfig(p_min=0.0, p_max=1.0); initial_point=[1.0, 0.0])
minus = continuation_branch(cubic, ContinuationConfig(p_min=0.0, p_max=1.0); initial_point=[-1.0, 0.0])

result = branch_reachability(cubic, [plus, minus],
    BranchReachabilityConfig(
        param_samples = [0.5],
        base_params   = [0.0],
        x_min = -1.5, x_max = 1.5, x_steps = 3,
        y_min = -0.4, y_max = 0.4, y_steps = 2,
        max_period = 4, iterations = 400,
        branch_ids = ["plus", "minus"],
    ))

sample = result.samples[1]
branch_reachability_fractions(sample)      # Dict("plus" => 0.5, "minus" => 0.5)
reachability_category_counts(sample)       # (matched=12, unmatched=0, ..., total=12)
reachability_category_fractions(sample)    # category fractions; sum to one
```

Every seed lands in exactly one of seven mutually-exclusive categories — `matched`, `unmatched`, `aperiodic`, `diverged`, `unresolved`, `stability_mismatch`, `outside_coverage` — and category fractions use the full seed census denominator, so `sum(values(reachability_category_fractions(sample))) ≈ 1`. Unstable branch segments attract zero fraction. Each `BranchReachabilitySample` also exposes per-branch `branch_periods` / `branch_stable` / `branch_covered` / `matched_counts` / `matched_fractions` and per-cell `assignment` / `status` / `match_distance` / `terminal_period` matrices (`branch_reachability_status_label(code)` maps a status code to its label).

The branch state at each knot is Newton-solved to the exact period-`T` fixed point at that knot (never a distant branch point), and a branch is `covered` only inside its continued range (± `param_tolerance`). Independent basin evidence can be supplied via `basins_crosscheck`; the reachability census is still recomputed and must match after strict provenance + periodicity checks:

```julia
basins = [basins_of_attraction(cubic, BasinsConfig(bif_param=0.5,
             x_min=-1.5, x_max=1.5, x_steps=3, y_min=-0.4, y_max=0.4, y_steps=2,
             max_period=4, iterations=400))]
result = branch_reachability(cubic, [plus, minus], cfg; basins_crosscheck=basins)  # rejected on any mismatch
```

Serialize with `serialize_branch_reachability_result` / `deserialize_branch_reachability_result` (format `"branch-reachability-v1"`).

### Continuous-time (Poincaré return map)

`branch_reachability` also accepts a `ContinuousODE` carrying a `PoincareSection`, running the same seven-category census on the section return map. Seeds are full-state initial conditions on the `(x_index, y_index)` grid; each seed's terminal orbit is detected on the section and reconstructed in projected coordinates, while branch fixed points are interpolated and Newton-corrected on the return map at the exact knot with stability recomputed from the return-map multipliers. The section must carry a full-state `template` (length = state dimension) so projected fixed points can be lifted for integration.

```julia
section = PoincareSection((u, t, integrator) -> u[2]; direction=:up, projection=[1], template=[0.0, 0.0])
sys = ContinuousODE(mdb!, 2, section, [:F], "MDB"; tspan_hint=8.0, default_params=[0.0])

result = branch_reachability(sys, branches,
    BranchReachabilityConfig(
        param_samples = [0.5], base_params = [0.0], param_index = 1,
        x_min = 0.75, x_max = 3.25, x_steps = 3,
        y_min = -0.1, y_max = 0.1, y_steps = 1,
        x_index = 1, y_index = 2,
        max_period = 2, iterations = 8,
        ode_solver = "auto", ode_reltol = 1e-9, ode_abstol = 1e-9,
        ode_tmax = Inf, threaded = true,
    ))
```

Integration is controlled by `ode_solver` (resolved by `select_ode_solver`), `ode_reltol`/`ode_abstol`, `min_crossing_time` (crossings ignored after the start), `ode_fd_step`, and `ode_tmax` (`Inf` uses the `tspan_hint`-scaled horizon). A branch whose return-map Newton solve does not converge is reported `uncovered`, and a seed the integrator cannot resolve is `unresolved` — neither throws nor fabricates a match. `basins_crosscheck` is **rejected** for `ContinuousODE` (the return-map census cannot prove identical crossing semantics against an independent basins census). For stiff systems (e.g. Murali–Lakshmanan–Chua) prefer `ode_solver="auto"` or `"rosenbrock23"`, tighten tolerances, and raise `tspan_hint`; the thesis validation recovers stable P1/P3/P3 MDB coexistence at `a=0.0155`.

## Parameter-robustness / tolerance fields

Two separate layers post-process a classified 2D operating map (a `BifurcationMapResult`) into a measure of tolerance robustness. Neither reruns the model.

**A. Deterministic regime-boundary margins.** `regime_boundary_distances(map_result; cells=nothing, status_codes=nothing, config=RegimeBoundaryConfig()) -> RegimeBoundaryResult` gives, for each known-regime cell, the physical Euclidean distance to the nearest regime boundary (plus per-axis single-parameter margins), computed with a generalized distance transform at the true grid coordinates (monotone nonuniform grids supported; ≤ one cell-diagonal discretization error). The 2D Euclidean value combines raw parameter coordinates, so it is meaningful only for commensurate units/scales or normalized axes; otherwise interpret the per-axis margins independently.

```julia
# Vertical regime split on a uniform grid: regime 1 for a < 5, regime 2 otherwise.
a = collect(0.0:1.0:10.0); b = collect(0.0:1.0:6.0)
labels = [a[i] < 5.0 ? 1 : 2 for i in eachindex(a), j in eachindex(b)]
resolved = trues(length(a), length(b))

rb = regime_boundary_distances(a, b, labels, resolved;
        config = RegimeBoundaryConfig(edge_policy = :ignore))
rb.distance[1, 1]     # 4.0  (cell centre a=0 to nearest boundary-cell centre a=4)
rb.distance_a[1, 1]   # 4.0  (single-parameter drift margin along a)
rb.distance_b[1, 1]   # Inf  (no boundary varies with b alone here)
regime_boundary_summary(rb)   # (n_valid, n_boundary, min_margin, median_margin, ...)
```

Unknown/unresolved cells never become a physical regime: they carry `NaN` margin and `valid = false`, and form a boundary for their known neighbours. `edge_policy` is `:censored` (default; caps at the domain-edge distance and flags `edge_censored` as a lower bound), `:boundary` (edge is a real boundary), or `:ignore` (raw distance, may be `Inf`). Status evidence (`cells::MapCellGrid` or a `status_codes` matrix, exactly one, provenance-validated) distinguishes detected-aperiodic / diverged / unresolved cells; without it the classification is explicitly periodicity-only (period `0` ⇒ unknown). Serialize with `serialize_regime_boundary_result` / `deserialize_regime_boundary_result` (format `"regime-boundary-v1"`).

**B. Probabilistic component-tolerance propagation.** `tolerance_regime_map(map_result, ToleranceConfig(...); cells=nothing, status_codes=nothing) -> ToleranceMapResult` perturbs each nominal cell's two parameters by stated tolerances and classifies each perturbed point by nearest physical-grid-cell lookup.

```julia
cfg = ToleranceConfig(
    tolerance_a = GaussianTolerance(0.5),   # std; zero is an exact Dirac delta
    tolerance_b = UniformTolerance(0.3),    # half-width
    n_samples   = 4000,
    seed        = UInt64(2024),
    threaded    = true,
)
tr = tolerance_regime_map(a, b, labels, resolved, cfg)
tr.nominal_probability[5, 3]    # P(stay in the nominal regime), with Wilson CI + binomial SE
tr.out_of_domain_probability    # mass leaving the sampled domain — retained, never renormalized
tolerance_regime_summary(tr)    # (n_regimes, n_effective, mean_nominal_probability, mean_entropy, ...)
```

Regime probabilities + unknown + out-of-domain partition 1 (never renormalized). Both tolerances zero ⇒ deterministic exact collapse (probability `1`, entropy `0`, CI `[1, 1]`, `n_effective = 0`, no RNG). Each cell uses an independent `Xoshiro` stream seeded by a stable `UInt64` mix of `(seed, i, j)`, so `threaded=false` and `threaded=true` give bitwise-identical results regardless of thread count. This is propagation through a finite classified-map surrogate, not model reruns or a tolerance proof. Serialize with `serialize_tolerance_map_result` / `deserialize_tolerance_map_result` (format `"tolerance-map-v1"`).

## Circuit Monte Carlo from part tolerances

`component_monte_carlo` draws random values for all parts of a circuit within their tolerances and classifies each resulting circuit by direct simulation. Any number of parts can vary, and each circuit is simulated at its own part values, so the result does not depend on the resolution of a precomputed map. For a quick scan over two independent parameters, use `tolerance_regime_map`.

```julia
parts = [CircuitPart(:C1,   1e-9,   0.05),     # ±5 %
         CircuitPart(:C2,   0.2e-9, 0.05),
         CircuitPart(:trim, 1.0,    0.01)]     # factor on a, trimmed to within 1 %

build(v) = (vilnius_oscillator(), [0.363 * v.trim, 30.0, v.C2 / v.C1])    # parameters a, b, ε

result = component_monte_carlo(build, parts; n=1000, seed=1)
accepted_fraction(point -> point.period == 0, result)    # chaos source: no stable period up to 32 found
```

- **`build`** receives the part values and returns `(system, parameters)`. Values passed to the system constructor can vary too, for example `(boost_converter(L=v.L, C=v.C, T=v.T), [v.Iref, v.E, v.R, 0.0])`.
- **`CircuitPart`** takes a relative tolerance. `distribution` is `:uniform`, `:gaussian` or `:loguniform`; `excluded` leaves out small deviations, for parts from which a tighter grade has already been removed. Parts with the same `lot` share a deviation within `lot_tolerance`.
- **`accepted_fraction`** applies the acceptance rule after the simulation, so another rule needs no new run. It returns an exact binomial interval. Circuits that diverged, stopped oscillating or failed to integrate are always rejected and are listed in `failed`. The rule `point.period == 0` also accepts the circuits listed in `unconfirmed`; use `point.closure_period == 0` to reject orbits that merely look periodic, such as chaos confined to very narrow bands.
- **`circuits_per_lot`** builds several consecutive circuits from the same lots. `lot_fractions` then gives the accepted fraction of each lot. Circuits from the same lot are correlated, so the interval counts every lot as one observation and is wide unless there are many lots.
- **Stored circuits** can be classified again by passing a vector of `NamedTuple`s in place of the parts; `part_values(result, i)` returns the part values of circuit `i` in this form.

A `DiscreteMap` needs explicit `initial_points`; a `ContinuousODE` starts from its default state.

Draws depend only on the seed, the part and the circuit number, and for parts that share a lot also on the lot name and `circuits_per_lot`. Results therefore do not change with the number of threads or when another part is added. Serialize with `serialize_component_monte_carlo_result` / `deserialize_component_monte_carlo_result` (format `"component-monte-carlo-v1"`).

`part_influence(accept, result)` ranks the parts by how strongly their values differ between the rejected and the accepted circuits. A part matters if its `separation` exceeds the `chance_level`. Two parts that act only through their ratio, such as `C1` and `C2` above, both show a reduced separation.

`classify_operating_point(sys, params, OperatingPointConfig(); initial_point=nothing)` classifies a single operating point in the same way. It returns the confirmed `period`, the `status`, the largest `multiplier` of the orbit and the `final_state`. See [analysis methods](analysis-methods.md#confirmed-periods-and-circuit-monte-carlo) for the confirmation rule.

### Widest acceptable tolerances

`widest_tolerance` finds the widest purchasable tolerance grades with which at most a given fraction of the circuits is rejected. It uses the `build` and `parts` of `component_monte_carlo`.

```julia
parts = [CircuitPart(:C1,   1e-9,    0.05),
         CircuitPart(:C2,   0.13e-9, 0.05),
         CircuitPart(:trim, 1.0,     0.01)]

build(v) = (vilnius_oscillator(), [0.4588 * v.trim, 30.0, v.C2 / v.C1])

result = widest_tolerance(build, parts, [:C1, :C2] => [0.01, 0.02, 0.05, 0.10];
                          accept=point -> point.period == 0, max_rejected=0.05)
result.widest    # [[0.1]]: ±10 % capacitors are acceptable
```

- **Grades** replace the tolerance of the listed parts; the others keep theirs. For several groups pass a vector, for example `[[:C1, :C2] => [0.01, 0.05], :R => [0.001, 0.01]]`. `widest` can then contain several combinations. Each of them is wider than any other in at least one group.
- **Search order.** The smallest grade is tested first, and a grade is tested only if all smaller ones were accepted. At a wider tolerance the rejected fraction can fall again, so a wide grade may pass on its own where a smaller one fails.
- **Decision.** With probability `confidence` (0.95 by default), no accepted grade has a true rejected fraction above `max_rejected`. Clear cases need about 100 to 200 circuits. A grade whose rejected fraction is close to the limit can remain `:undecided` after `n` circuits, and the search treats it as not accepted. A larger `n` may settle it.
- **`widest_tolerance_summary(result)`** lists the decision and the counts of every tested grade. `result.tests` also holds all circuits; pass `test.monte_carlo` to `part_influence` to see which part causes the rejections.
- **No grade accepted.** `widest` is empty when the smallest grade was rejected or left undecided. `part_influence` then shows whether a part outside the listed groups is the cause. For a chaos source, this often means that the set point lies close to a periodic window; try a different set point. With two parameters, `tolerance_regime_map` shows where the nominal regime is most likely to survive the tolerances.

To estimate the rejected fraction itself, run `component_monte_carlo` with a fixed `n`. The fraction seen in a test is biased, because the test stops as soon as the decision is clear. Serialize with `serialize_widest_tolerance_result` / `deserialize_widest_tolerance_result` (format `"widest-tolerance-v1"`).

### Drift with temperature and ageing

`component_drift` follows the circuits that work when they are built through a range of temperatures, operating hours or any other condition given as a number, and reports how many keep working.

```julia
parts = [CircuitPart(:C1, 1e-9, 0.05), CircuitPart(:C2, 0.13e-9, 0.05), CircuitPart(:trim, 1.0, 0.01),
         CircuitPart(:tc_trim, 1.0, 100e-6)]    # 1 + temperature coefficient: ±100 ppm/K

function build(v, temperature)
    a = 0.4588 * v.trim * (1 + (v.tc_trim - 1) * (temperature - 25))
    b = 30.0 * 298.15 / (273.15 + temperature)    # thermal voltage
    return vilnius_oscillator(), [a, b, v.C2 / v.C1]
end

result = component_drift(build, parts, 0:12.5:50; reference=25, accept=point -> point.period == 0, n=100)
surviving_fraction(result)    # share of the working circuits that work at every temperature
first_failures(result)        # between which temperatures each of the others fails
part_influence(result)        # which parts separate the two groups
```

- **`build(v, condition)`** contains the dependence of the parts on the condition, so any law can be used. Draw a temperature coefficient as a part with the nominal value `1`, as above. If it is distributed around another value, use for example `CircuitPart(:tc, 1 + 350e-6, 350e-6)`.
- **Reference.** All circuits are first classified at `reference`, normally the temperature or the time at which they are built and trimmed. This result is stored in `result.at_reference`, and only the circuits accepted there are followed, outwards in both directions, until they fail.
- **Starts.** At every condition a circuit is started from its initial states and, with `follow=true`, also from its final states at the previous condition. The first case is a circuit switched on at that condition, the second one a circuit that stays on. The two can end in different regimes; `first_failures` shows which start was rejected. The state is carried over in the coordinates of the model and displaced by a hundredth of the closure tolerance to represent noise. An ODE that depends on time needs `follow=false`.
- **Steps.** The steps are halved until the fraction settles, at most `max_halvings` times, and `result.refinement` shows how it changed. Steps that are too large can miss a failure or cause one; see [Scientific interpretation](scientific-interpretation.md).
- **Computing time.** Three halvings take up to 12 times the work of the first pass. Try a small `n` and `max_halvings=0` first.
- **Failed circuits.** `build(part_values(result.at_reference, f.circuit), f.first_rejected)` returns the system and the parameters of a failure `f` from `first_failures`.
- **Combined conditions.** For a circuit that ages and heats up at the same time, let the condition be the position along a path from `0` to `1` and compute both quantities in `build`.
- **Uneven scales.** Steps are halved at their arithmetic midpoint. For a law that is logarithmic in time, use the logarithm of the hours as the condition.

An oscillator between 0 and 60 °C and a boost converter with an ageing capacitor are worked through in [`docs/examples/component_drift.jl`](examples/component_drift.jl). Most coefficients come from datasheets, and the assumed ones are marked. Serialize with `serialize_component_drift_result` / `deserialize_component_drift_result` (format `"component-drift-v1"`).

Manufacturers publish the following laws, which can be written into `build`:

| Part | Law | Source |
| --- | --- | --- |
| Thin-film resistor | `ΔR/R = d0 * 2^((T - T0) / 30) * (t / t0)^(1/3)`, with the film temperature `T` in °C and the drift `d0` after `t0` hours at `T0` | [Vishay 28809](https://www.vishay.com/docs/28809/driftcalculation.pdf) |
| X7R ceramic capacitor | `C = C0 * (1 - A/100 * log10(t))`, with `A` in percent per decade and `t` in hours; heating above the Curie point restarts the ageing | [Vishay 45263](https://www.vishay.com/docs/45263/timedepcapdrix7rmlccexptoconstdcbiasvolt.pdf) |
| Aluminium electrolytic capacitor | The life doubles for every 10 °C below the rated temperature, down to 40 °C; no law for the loss before the end of life | [Nichicon CAT.8101H](https://www.nichicon.co.jp/english/products/pdf/aluminum.pdf) |

Where a datasheet gives only a life-test limit, that limit is the largest change permitted after the test and describes the worst case.

### Clock jitter and current-reference noise

`noise_regime` finds the regime of a map whose parameters change in every cycle, such as a converter with clock jitter or a noisy current reference. `escape_rate` counts how often the noise drives the converter out of its periodic orbit.

```julia
sys = boost_converter(clock_parameter=true)    # adds the clock period T to the parameters
params = [4.87, 10.0, 20.0, 0.0, 100e-6]       # Iref, E, R, Sc, T in the period-3 window

result = noise_regime(sys, params, CycleNoise(:T, 0.003); initial_point=[15.0, 0.8])
result.regime                                  # :periodic, the orbit persists for all 100,000 cycles
result.scatter                                 # rms deviation of voltage and current at each orbit point

rates = escape_rate(sys, params, CycleNoise(:T, 0.001); initial_point=[15.0, 0.8], factors=3:6,
                    cycles=10_000_000)
rates.levels                                   # escapes per cycle at 0.3 to 0.6% jitter
acceptable_noise(rates, 100_000)               # largest level with at most 5% probability of an escape in 100,000 cycles
```

- **`CycleNoise(parameter, amplitude)`** gives one parameter an independent Gaussian deviation in every cycle. The amplitude is the standard deviation divided by the nominal value for this default kind. Pass a vector of `CycleNoise` to combine several sources.
- **Clock jitter.** Use the default kind for a free-running oscillator, in which every clock period has its own error. Use `kind=:edge` for a clock locked to a stable reference oscillator, in which every edge has its own timing error and a long period tends to be followed by a short one. The docstring of `CycleNoise` relates the amplitude to the rms period jitter and the cycle-to-cycle jitter of a datasheet.
- **Spread spectrum and wander.** Pass the deviation of each cycle as `sequence`; it is multiplied by the amplitude and repeated. When its length and the period of the orbit have a common factor, the effect can depend on the orbit point at which the sequence starts. `escape_rate` covers all these positions, while `noise_regime` starts the sequence at the first orbit point; use `circshift` to test the others. A frequency error that is constant in time is a part tolerance, so describe it with `CircuitPart`.
- **Converters.** `boost_converter`, `boost_converter_description` and `buck_converter_description` accept `clock_parameter=true`. `buck_converter_description` also has a `blanking` time, during which the comparator is ignored after the clock edge.
- **Noise levels.** `factors` multiplies the amplitudes of all sources, so their ratio stays the same. To show that the probability of an escape in `N` cycles is at most 5%, simulate about `60 N` cycles per level or more. `acceptable_noise` throws an error that states the required number when there are too few.

Period-1 operation with and without slope compensation, the period-3 window and a spread-spectrum clock are worked through in [`docs/examples/cycle_noise.jl`](examples/cycle_noise.jl). Serialize with `serialize_noise_regime_result` / `deserialize_noise_regime_result` (format `"noise-regime-v1"`) and `serialize_escape_rate_result` / `deserialize_escape_rate_result` (format `"escape-rate-v1"`).

### Noise in circuit equations

`noise_regime` and `escape_rate` also accept a `ContinuousODE` with noise in its equations, such as the noise of an amplifier or of a resistor.

```julia
sys = vilnius_oscillator()
params = [0.373, 30.0, 0.2]                     # a, b, ε in a period-4 window
noise = CircuitNoise(2, 1.7e-4; bandwidth=1.6)  # added to the second equation

result = noise_regime(sys, params, noise)
result.regime                                   # :periodic
result.scatter                                  # rms deviation of the section coordinates at each orbit point
result.predicted_scatter                        # the same from the linearised equations

rates = escape_rate(sys, params, noise; factors=[300, 1000, 3000], cycles=10_000)
rates.levels                                    # escapes per return at 300 to 3000 times this noise
```

- **`CircuitNoise(equation, density; bandwidth)`** gives the noise as a spectral density, as datasheets do, in the units of the equation to which it is added. For a noise current of `i` A/√Hz into a capacitor `C`, the voltage equation receives `i / C`. The conversion for dimensionless equations is given in the docstring of `CircuitNoise`.
- **Bandwidth.** The wider the bandwidth, the more steps the solver needs. The circuit responds little to noise far above its oscillation frequency, so ten times this frequency is usually enough. Double the bandwidth to check that the result does not change.
- **Several sources.** Pass a vector of `CircuitNoise`. All sources are independent, also when they act on the same equation with different bandwidths. Replace sources with the same equation and bandwidth by one source with the density `√(d₁² + d₂²)`.
- **Computing time.** Simulating one return of the Vilnius oscillator takes about a millisecond, and several times longer when the noise is so strong that the circuit often leaves the neighbourhood of its orbit.

The conversion of an amplifier's datasheet noise and the noise levels at which two periodic windows are lost are worked through in [`docs/examples/circuit_noise.jl`](examples/circuit_noise.jl).

## Experimental mode-sequence assimilation

`load_mode_sequence_csv` reads measured operating modes along one swept parameter from a strict CSV contract. The default required columns are `parameter` and `mode`; an optional `weight` column supplies positive observation weights. Values must be finite and strictly increasing. Common labels are compared semantically (`P1`, `period 1`, and `1` are equivalent; `chaos`, `aperiodic`, and `UPI-*` share the aperiodic class) while the original labels remain available for plots.

```csv
parameter,mode,weight
0.05,P1,1
0.20,period 1,1
0.35,UPI-1,0.5
```

Extract a route from a computed operating map and assimilate the measurements:

```julia
measured = load_mode_sequence_csv("hardware_modes.csv";
    parameter_name=:a, source="Hardware")

route = operating_map_cross_section(map_result;
    varying_parameter=:a,
    fixed_value=0.07,
    status_codes=map_status_codes)

alignment = assimilate_mode_sequence(measured, route;
    config=ModeAssimilationConfig(
        experimental_scale=1.0,
        experimental_offset=0.0,
        transition_tolerance=0.005,
    ))

mode_assimilation_summary(alignment)
plot_mode_sequence_alignment(alignment)
```

The affine map `aligned = experimental_scale * measured + experimental_offset` handles unit conversion and calibrated axis offsets without rewriting the source data. Each observation is reported as matched, mismatched, unresolved prediction, or outside coverage. `agreement_score` uses only comparable observation weight, `coverage` reports the comparable fraction, and `overall_score` conservatively divides matched weight by all uploaded weight.

Mode changes are interval-censored between adjacent measurements. A transition matches only when a computed transition has the same ordered mode pair and falls inside the measured interval expanded by `transition_tolerance`; matching is one-to-one. The result separately reports transition precision, recall, F1, missing measured transitions, and unexpected computed transitions. Interfaces involving unresolved computed modes are excluded rather than treated as physical transitions. `serialize_mode_sequence_alignment` / `deserialize_mode_sequence_alignment` preserve the complete versioned result (`"mode-sequence-alignment-v1"`).

## Hardware acceptance against certificates

`hardware_acceptance_test` composes a measured route, an operating-map cross-section, a robust-chaos certificate (`RobustChaosCertificate` or `RobustChaosRegionResult`), and optional boundary/tolerance fields into an accept/reject/refuse verdict. It does not rerun the system. Mismatched observations are named, mapped to the certified operating point, and compared with the local margin when one is supplied.

```julia
boundary = regime_boundary_distances(map_result; status_codes=map_status_codes)

acceptance = hardware_acceptance_test(
    measured,
    route,
    region_certificate;
    boundary,
    config=HardwareAcceptanceConfig(axis_calibration=:identity),
)

acceptance.verdict           # :accepted, :rejected, :inconclusive, or :refused
acceptance.mismatches        # named observations with margin status
hardware_acceptance_summary(acceptance)
```

Axis calibration is explicit. `axis_calibration=:provided` requires a `ModeAssimilationConfig`; `:identity` uses the measured coordinates directly; `:transition_affine` estimates scale and offset from at least two matching measured/model transition anchors and returns `:refused` when that calibration is underdetermined. `:accepted` requires an accepted certificate verdict (default `:certified`) and no falsifying mismatch. A mismatch can remain acceptable only when its required shift is within the supplied local margin plus `margin_slack`; missing or unresolved margins make the result inconclusive rather than silently accepting the hardware claim. Serialize with `serialize_hardware_acceptance_result` / `deserialize_hardware_acceptance_result` (format `"hardware-acceptance-v1"`).

## Switching-event diagnostics

`switching_event_diagnostics(sys, states, params) -> Dict{String,Any}` reports how close sampled states come to a system's `SwitchingEvent` guards (e.g. the switching surfaces of the buck / boost converters). `states` is a vector of state samples; `params` is either one shared parameter vector or one vector per sample. The returned dict summarizes proximity across all events: `eventCount`, `sampledPointCount`, `nearEventCount`, `nearestEvent`, `minDistance`, `minNormalizedDistance`, a per-event `events` array (each with `name`, `kind`, `near`, `minDistance`, ...), any guard-evaluation `warnings`, and a `status` (`"ok"`, `"warning"`, or `"unavailable"` when the system declares no switching events). This is the same producer behind `continuation_branch_diagnostics(...; include_switching_events=true)` and the 2-D map switching diagnostics.

## Filippov grazing and sliding for flows

For `ContinuousODE` systems with scalar `SwitchingEvent` guards, `filippov_guard_diagnostic(sys, event_name, state, params)` evaluates the flow-side nonsmooth test functions: the guard value `h(x,p)`, guard normal `∇h`, normal velocity `∇h⋅f`, and second normal derivative along the flow. Generic grazing requires `h = 0`, `∇h⋅f = 0`, and nonzero second normal derivative; degenerate tangencies are reported explicitly rather than promoted to grazing.

```julia
sys = my_piecewise_flow()  # ContinuousODE with a SwitchingEvent named "impact"
diag = filippov_guard_diagnostic(sys, "impact", state, params)

grazing = filippov_grazing_points(
    sys,
    FilippovGrazingConfig(event_name="impact", t_stop=100.0);
    params=params,
    initial_point=u0,
)
grazing.status          # :grazing, :degenerate, :not_found, or :warning
grazing.points          # Vector{FilippovGrazingPoint}
```

`filippov_grazing_locus(sys, FilippovGrazingLocusConfig(...))` assembles a two-parameter grazing locus by solving a signed guard-margin condition on repeated secondary-parameter slices. This is a compact flow-grazing locus tool, not a full hybrid-segment continuation engine.

Sliding classification is separate because it needs the two one-sided vector fields. `filippov_sliding_segments(event, states, params, f_minus, f_plus)` classifies sampled guard-surface segments as `:attracting`, `:repelling`, `:crossing`, or `:degenerate` from the signs of the two one-sided normal velocities. `f_minus` is the vector field on `h < 0`; `f_plus` is the field on `h > 0`.

`FilippovGrazingResult`, `FilippovGrazingLocusResult`, and `FilippovSlidingResult` are plain data. Use `serialize_filippov_grazing_result` / `deserialize_filippov_grazing_result`, `serialize_filippov_grazing_locus_result` / `deserialize_filippov_grazing_locus_result`, and `serialize_filippov_sliding_result` / `deserialize_filippov_sliding_result` for strict, versioned JSON-plain persistence.

## Map normal forms and special points

`map_normal_form(sys, kind, state, params; period=1)` computes the local coefficient for a fold (`kind=:fold`), flip (`:pd`), or Neimark-Sacker point (`:ns`) of the period-`N` map `G=F^N`. The overload `map_normal_form(sys, point::MapSpecialPoint, params)` uses the point's kind, state, and period. Discrete maps use nested ForwardDiff directional derivatives. Continuous ODEs use centered finite differences of the Poincare return map and require three successive step sizes to agree in sign, classification, and scale. `normal_form_fd_step` controls the initial scale (default `3e-3`); the implementation increases it adaptively when integration error dominates.

The implementation uses the standard Kuznetsov/MATCONT map convention. The right eigenvector has Euclidean norm one and the left eigenvector is scaled so the Hermitian product `dot(p,q)=1`. Complex multilinear forms are evaluated by real/imaginary multilinear expansion because ForwardDiff accepts real directions.
The formulas follow Kuznetsov, *Elements of Applied Bifurcation Theory*, map
normal forms (DOI `10.1007/978-1-4757-3978-7`).

- Fold: `b = 1/2 <p,B(q,q)>`. Its sign depends on the real eigenvector orientation, so the result only reports `:nondegenerate` or `:degenerate`.
- Flip: `c = 1/6 <p,C(q,q,q)> + <p,B(q,h20)>`, where `h20=(I-A)^-1 B(q,q)/2`. `c>0` is supercritical/soft and `c<0` is subcritical/hard.
- Neimark-Sacker: `d = Re(conj(lambda)/2 * (<p,C(q,q,qbar)> + <p,B(h20,qbar)> + 2<p,B(h11,q)>))`, where `h11=-(A-I)^-1 B(q,qbar)` and `h20=-(A-lambda^2 I)^-1 B(q,q)`. `d<0` is supercritical and `d>0` is subcritical.

`MapNormalForm` is plain data with `kind`, `coefficient_name` (`:b`, `:c`, or `:d`), an optional `coefficient`, `criticality`, `status`, and the exact `convention`. Degenerate coefficients, strong resonances, near-singular homological equations, multiple simultaneously critical NS pairs, unstable finite-difference steps, and unavailable critical eigenvectors carry explicit statuses; no coefficient is fabricated when evaluation is unreliable.

`map_special_points(sys, branch, base_params)` locates period-doubling (`:pd`), fold (`:fold`), and Neimark-Sacker (`:ns`) points on a continued map / Poincare return-map branch. BifurcationKit's residual-convention detector misses map period-doublings (multiplier `mu = lambda + 1`, so `mu -> -1` never crosses the imaginary axis); this routine detects sign changes of `det(J-I)` (fold), `det(J+I)` (flip), and `abs(mu_c)-1` for each non-real conjugate pair (NS), then refines each by arclength bisection with a fixed-point re-solve. Real multipliers near `+1` or `-1` are not accepted as NS points. Results are sorted and deduplicated by kind, parameter, and (for NS points) critical multiplier, so distinct simultaneous pairs remain distinct.

```julia
branch = continuation_branch(boost_converter(), ContinuationConfig(p_min=1.2, p_max=1.95, ds=0.005, param_index=1), 1;
                             initial_point=[17.4, 1.11], params=[1.5, 10.0, 20.0, 0.0])
sp = map_special_points(boost_converter(), branch, [1.5, 10.0, 20.0, 0.0]; detect=[:pd])
sp[1].kind             # :pd
sp[1].param            # subharmonic period-doubling (μ = -1), missed by branch.branch.specialpoint
sp[1].critical_multiplier
sp[1].normal_form     # MapNormalForm, attached by default
```

Each `MapSpecialPoint` carries `kind`, `param`, `state`, `multipliers`, `critical_multiplier`, `test_value`, `period`, `converged`, and optional `normal_form`. Pass `attach_normal_forms=false` to skip coefficient evaluation. Complex-conjugate pairs contribute a non-negative factor to each fold/flip determinant, so NS crossings are not reported as PD/fold. On the Henon map the located period-1 flip (`a=0.3675`) and fold (`a=-0.1225`) match their closed-form values.

`serialize_map_normal_form` / `deserialize_map_normal_form` and `serialize_map_special_point` / `deserialize_map_special_point` provide strict, versioned JSON-plain dictionaries. Complex multipliers are represented as `[real, imag]` pairs.

## Border-collision classification

`border_collision_classify(A_L, A_R; switching_normal=nothing, period=1, transversality=nothing)` classifies a border-collision bifurcation of a **continuous** piecewise-smooth map from its two one-sided ordered `q`-return Jacobians `A_L` (guard-negative branch) and `A_R` (guard-positive branch), using the Feigin/Simpson/di Bernardo determinant signs: `sign(det(I-A_L)·det(I-A_R))` gives persistence (`>0`) vs nonsmooth fold (`<0`), and `sign(det(I+A_L)·det(I+A_R))` gives companion `2q`-cycle creation (`<0`). The four generic scenarios are `:persistence`, `:nonsmooth_fold`, `:persistence_with_companion_cycle`, and `:nonsmooth_fold_with_companion_cycle`. LU-derived determinant signs are authoritative and genericity is based on eigenvalue distance to `±1`; the `σ₊`/`σ₋` real-eigenvalue counts are tolerance-aware diagnostics (`sigma_reliable`). Stability is reported separately (one-sided and, for `status == :ok`, companion spectral radii); no chaos, robust-chaos, period-adding, or torus verdict is inferred.

`border_collision_at_cycle(sys, cycle, params; period=nothing, param=NaN, events=switching_events(sys))` classifies a real period-`q` cycle of a continuous piecewise-smooth `DiscreteMap`. `cycle` is the vector of `q` phase states or a single seed (the orbit is then reconstructed). Every switching-guard component is evaluated at every phase; a single generic colliding phase is required, and the two ordered `q`-return Jacobians differ only at that phase — its one-sided Jacobians use forced one-sided finite differences with Richardson `δ`-refinement (robust where branch selection invalidates automatic differentiation at the border), interior phases use AD.

`border_collision_points(sys, branch::BranchResult, base_params; events=switching_events(sys))` scans a continued map / return-map branch for crossings (sign changes of the signed nearest-border guard value between adjacent points), refines each honestly in both the parameter and the periodic state (bisection with a Newton re-solve of the period-`q` fixed point), deduplicates, and classifies. A finite-difference `d(guard)/d(param)` across the bracket is passed through as the transversality measure.

The colliding phase is projected onto the switching manifold before its one-sided Jacobians are formed, and a `δ` whose stencil falls on the wrong side of a curved guard is skipped. Bisection runs to the resolution of the bracket. A midpoint solve counts only when it has the true period, starts at the seeded phase and lies near the seed. A failed solve is reseeded from the current bracket ends, and the branch endpoint nearer the border is the fallback. A phase lying on another border at the collision, including borders not in `events`, may touch that border or cross it together with the primary one. It is accepted when every refinement bracket, from the widest to the tightest, puts it on the same side of that border before and after the collision. It then contributes the matching one-sided Jacobian, and a warning names it. When two borders cross together and the scanned one fails the continuity check, each co-crossed border is tried as the colliding phase, so the reported `event_name` can be a border that was not in `events`. A collision whose sides cannot be established is reported with status `:multiple_border_phases`. On the peak-current `boost_converter` with the parameter sets of Banerjee, Ranjan and Grebogi (2000) this reproduces the published period-2 and period-8 collisions with the default events, and at their period-4 point, where the paper reports no bifurcation, the two return Jacobians agree.

Continuity is verified as the switching-manifold rank-one condition (`A_L-A_R` rank one with row space the switching normal); a violation yields status `:noncontinuous` and classification is refused, while an incorrectly sized, non-finite, or zero supplied normal yields `:invalid`. Genericity (`:degenerate` on a `±1` eigenvalue), transversality (`:nontransversal`), an absent/ambiguous colliding phase (`:unavailable` / `:multiple_border_phases`), and invalid inputs (`:invalid`) each carry an explicit status and never produce a generic scenario; companion-cycle fields are populated only for `status == :ok`, and admissibility is left `nothing`.

```julia
# Simpson (2014) 1D fold-with-companion fixture: a_L = 2, a_R = -1.5.
c = border_collision_classify(reshape([2.0], 1, 1), reshape([-1.5], 1, 1); switching_normal=[1.0])
c.scenario            # :nonsmooth_fold_with_companion_cycle
c.persistence_product # < 0 (nonsmooth fold)
c.companion_product   # < 0 (companion 2-cycle created)
c.status              # :ok
```

`BorderCollisionClassification` and `BorderCollisionPoint` are plain data with full provenance (event, guard component, period, colliding phase, itinerary, `A_L`/`A_R`, determinant invariants, spectra, `σ` counts, stability, continuity residual, transversality, status, scenario, companion-cycle existence/stability, and a conservative inference string). `serialize_border_collision_classification` / `deserialize_border_collision_classification` and `serialize_border_collision_point` / `deserialize_border_collision_point` provide strict, versioned JSON-plain dictionaries (complex spectra as `[real, imag]` pairs; nullable fields as `null`).

`border_scenario_predict(A_L, A_R; switching_normal=...)` builds on a successful classification. For 2D continuous BCNF-compatible data it reduces the one-sided Jacobians to `tau=tr(A)`, `delta=det(A)` and evaluates the Banerjee-Yorke-Grebogi trapping inequality plus Glendinning's transverse-homoclinic condition. The result is a `BorderScenarioPrediction` with `robust_chaos_verdict` such as `:glendinning_fixed_point_candidate`, `:byg_trapping_candidate`, `:inside_bcnf_rc_wedge`, or `:outside_bcnf_rc`. These are local normal-form candidates, not global proofs for the original nonlinear map.

For scalar data, `border_scenario_predict` and `border_period_adding_order(max_level)` expose the Farey/Stern-Brocot symbolic ordering used by 1D discontinuous piecewise-linear period-adding theory. The library deliberately does not transfer those theorems to the continuous 2D BCNF. Use `border_scenario_verify(sys, prediction; param_index, base_params, param_min, param_max, initial_point, ...)` to run a targeted sweep of the actual map: scalar predictions compare observed periods with the predicted/expected prefix, while BCNF robust-chaos candidates require a configured fraction of high-period/aperiodic samples with positive finite-time largest-Lyapunov estimates. This is verification evidence for the sampled map and settings, not a global proof. `serialize_border_scenario_prediction` / `deserialize_border_scenario_prediction` and `serialize_border_scenario_verification` / `deserialize_border_scenario_verification` provide versioned JSON-plain forms.

## Codim-2 curve tracking and normal-form classification

`codim2_curve` assembles a traced curve in a two-parameter plane by sweeping a secondary parameter and running a 1D continuation slice along the primary parameter at each secondary value.

```julia
using StaticArrays

affine = DiscreteMap(
    (x, p) -> SVector(p[1] * x[1] + p[2]),
    1,
    [:a, :b],
    "Affine map",
)

curve = codim2_curve(affine, Codim2Config(
    continuation=ContinuationConfig(
        p_min=-1.4,
        p_max=-0.6,
        ds=0.02,
        dsmax=0.05,
        detect_bifurcation=3,
        param_index=1,
    ),
    second_min=-0.3,
    second_max=0.3,
    second_steps=24,
    second_param_index=2,
    fixed_params=[-1.2, 0.0],
    bifurcation_kind=:pd,
); initial_point=[0.0])

plot_codim2(curve)
```

`Codim2CurveResult` stores the stitched curve (`primary_values` / `secondary_values`), a `valid_mask`, all per-slice `raw_candidates`, per-slice provenance (`candidate_sources`, `slice_statuses`, `slice_messages`), and the engine metadata (`engine`, `tracking_anchor`, `tracking_tolerance`). `Codim2Config.threaded` now defaults to `false`; enable it explicitly only when you are comfortable running multiple continuation slices concurrently on your Julia build / dependency stack.

### Defining-system engine

Setting `engine=:defining_system` on `Codim2Config` continues the bifurcation
condition itself instead of stitching slices: the fixed-point equation of the
period-`N` map is augmented with the eigenvector condition for the defining
multiplier (`:pd` → −1, `:fold` → +1) and the augmented system is continued in
the secondary parameter with pseudo-arclength continuation. One anchor slice
seeds the curve; every candidate is verified against the actual return-map
multiplier before seeding, and per-sample diagnostics (`fixed_point_residuals`,
`multipliers`) let each returned point be checked against the defining
condition. Points are solved to Newton tolerance (slice tracking is limited to
half the branch sampling distance), and the curve can follow folds of the locus
itself (`curve_fold_secondary_values`). Returns `Codim2ContinuationResult`
(arc-ordered `primary_values`/`secondary_values`, per-sample `states` and
`defining_vectors` columns, seed metadata); `plot_codim2` and
`save_result`/`load_result` accept it, and
`serialize_codim2_continuation_result`/`deserialize_codim2_continuation_result`
provide the JSON-plain wire form. `:ns` curves carry the complex defining
vector in `defining_vectors`/`defining_vectors_imag` and the multiplier angle
in `phase_angles`. The optional
`curve_continuation` config controls the secondary-parameter leg (bounds,
step sizes, Newton settings); its `param_index`/`linked_param_indices` are
ignored — the leg always continues the secondary parameter
(`second_param_index`). `nothing` derives conservative settings from the
secondary grid.

Once a `Codim2ContinuationResult` has been produced, a test-function pass can locate organising
codimension-2 points along the locus:

```julia
# Default: all six kinds.  Coefficient detectors (:cusp, :generalized_flip, :bautin) are
# skipped without error when base_params is absent — safe to call on any locus.
pts = codim2_special_points(sys, result)

# Explicit subset with parameter info for coefficient detectors:
pts = codim2_special_points(sys, result;
    detect=[:cusp, :generalized_flip, :fold_flip,
            :resonance_1_1, :resonance_1_2, :bautin],
    base_params=[p1_base, p2_base],
    param_index=1, second_param_index=2)
```

Each returned `Codim2SpecialPoint` carries `kind`, `locus_kind`, `primary_param`,
`secondary_param`, `state`, `multipliers`, `test_value`, `period`, `converged`,
`status` (`:interpolated`, `:sampled`, or `:unavailable`), `normal_form` (the
codim-1 coefficient used by coefficient detectors), and `codim2_normal_form`
when the local codim-2 reduction is available. `normal_form` stays `nothing`
for interpolated coefficient-zero points because attaching a nonzero bracketing
form would be misleading. Near-zero locus samples are reported as
`status=:sampled` using the configurable `test_tolerance`; sign-change brackets
are reported as `status=:interpolated`. Points are sorted by
`(kind, secondary_param, primary_param)` and deduplicated.

`codim2_normal_form(sys, kind, state, params; kwargs...)` returns a
`Codim2NormalForm` with paired `coefficient_names`/`coefficients`,
`criticality`, `status`, and a convention string. It reports `:ok` only for
the reductions the library can evaluate conservatively: cusp cubic coefficient
at a true cusp, scalar generalized flip after removing even coordinate terms,
Bautin/Chenciner radial coefficient when the amplitude estimate is direction
stable, fold-flip multiplier-gap nondegeneracy, and 1:1/1:2 resonance gaps.
Otherwise it returns explicit unavailable statuses such as `:not_codim2`,
`:near_singular`, `:reduction_unavailable`, or `:multipliers_unavailable`.

`serialize_codim2_normal_form`/`deserialize_codim2_normal_form` provide the
JSON-plain normal-form wire form. `serialize_codim2_special_point` writes
format `"codim2-special-point-v2"` with a `codim2NormalForm` field;
`deserialize_codim2_special_point` still reads v1 payloads that predate that
field.

**ArgumentError policy**: explicitly listing `:cusp` (`:fold` locus), `:generalized_flip`
(`:pd` locus), or `:bautin` (`:ns` locus) in `detect` without `base_params` raises
`ArgumentError`.  Inapplicable kinds (wrong locus) return empty without error so the default
all-kinds pass works everywhere.

## Periodic skeleton search

Skeleton search finds periodic orbits at one parameter value by Newton iteration from a seed grid.

```julia
skeleton = find_periodic_skeleton(
    henon_map(),
    1:4,
    1.2;
    params=[1.2, 0.3],
    search_min=[-2.0, -1.0],
    search_max=[2.0, 1.0],
    n_initial=15,
)
```

Each returned item includes the period, point, multipliers, and a stability flag.

## Automatic continuation atlas

The atlas pipeline combines a reconnaissance sweep, optional closure-threshold calibration, window detection, skeleton recovery, continuation, gap retries, optional branch switching, optional sparse-tail auto-refinement for discrete and continuous branches, and optional seed reuse.

For high-period discrete-map branches, continuation now phase-canonicalizes the recorded representative point along the orbit before results are returned. That keeps `x1`, `x2`, … summaries and saved branch payloads from spuriously hopping between different phases of the same smooth orbit family. Continuous-time branches keep their existing plot-time phase alignment, while atlas auto-refinement now also applies to under-resolved continuous Poincare branches.

Sparse-tail detection targets two distinct under-resolution patterns. Individual large parameter gaps (the dotted tails PALC leaves when its step ramps toward `dsmax`) are flagged once a gap exceeds `0.7 * dsmax`, so densely sampled branches with only a coarse tail are refined locally around that tail. Separately, a uniformly coarse short branch (e.g. a six-point branch-switch probe) is fully re-swept — but only when its *median* gap is itself a large fraction of `dsmax`. That median-gap gate prevents a branch with a fine interior and a single sparse tail from being re-swept end to end and pushed past its real parameter support. Both heuristics are expressed relative to `ds`/`dsmax`, so they apply uniformly to every discrete and continuous system rather than being tuned to any one map.

```julia
sys = henon_map()

atlas = continuation_atlas(sys, AtlasConfig(
    periods=[1, 2, 4],
    brute_force=BruteForceConfig(
        param_min=0.0,
        param_max=1.4,
        param_steps=160,
        iterations=500,
        transient=320,
        fixed_params=[1.0, 0.3],
    ),
    continuation=ContinuationConfig(
        p_min=0.0,
        p_max=1.4,
        ds=0.01,
        dsmax=0.05,
        max_steps=1000,
    ),
    # Use recon_calibration=:auto when the closure threshold should be derived
    # from the run's own periodic/aperiodic evidence instead of fixed manually.
    recon_calibration=:auto,
    adaptive_recon=true,
    branch_switching=true,
    reuse_neighbor_seeds=true,
    # Sparse-tail auto-refinement (on by default). Each accepted branch may be densified for up to
    # `auto_refine_max_passes` passes before coverage scoring.
    auto_refine_sparse_branches=true,
    auto_refine_max_passes=1,
); params=[1.0, 0.3])

branches = atlas_branches(atlas)
plot_overlay(atlas.brute_force, branches)
```

Set `auto_refine_sparse_branches=false` (or `auto_refine_max_passes=0`) to disable refinement and accept branches exactly as continuation returns them; raise `auto_refine_max_passes` to densify stubborn tails over additional passes. Each branch's per-attempt outcome is reported in its diagnostics under `autoRefineApplied`, `autoRefineReason`, `autoRefineIntervalsDetected`, and `autoRefinePointCountBefore`/`After`.

Set `recon_calibration=:auto` to replace the fixed `recon_precision` with a run-specific threshold. Both estimated scales are closure *ratios* in the units `recon_precision` is compared against (tail closure distance over the local state scale), not absolute distances. The noise scale comes from periodic anchors whose own orbit closes to numerical precision — Newton-confirmed, and admitted only within `recon_calibration_min_separation` of the solver/Newton tolerance floor, since a chaotic attractor's embedded periodic orbits make Newton verification alone uninformative about the sampled orbit. The recurrence scale comes from the smallest-ratio samples that stay aperiodic under an extra-transient recheck. The selected threshold, both scales, separation margin, anchor counts, `scaleUnits`, and any refusal status are stored in `atlas.diagnostics["reconCalibration"]`. If the scales do not separate, window recovery is skipped and robust-chaos certificates treat the atlas layer as inconclusive.

Threaded and serial atlas runs return the same records. To bound the work of a run reproducibly, set `max_recovery_attempts`, which caps window-recovery searches in the atlas's serial order; `time_budget_s` caps wall-clock time instead, so a run it stops is not reproducible. Searches a budget refuses stay in the result as `:unattempted` windows and `:budget_exhausted` gaps, and `atlas.diagnostics` records `workBudgetExceeded`, `timeBudgetExceeded`, `recoveryAttempts`, and `reproducible`.

Important atlas output fields:

| Field              | Meaning                                                                         |
|--------------------|---------------------------------------------------------------------------------|
| `brute_force`      | Reconnaissance-derived brute-force cloud used for plotting                      |
| `recon_samples`    | Period/status/confidence samples from the reconnaissance pass                   |
| `windows`          | Candidate periodic windows segmented from the reconnaissance data               |
| `branch_records`   | Recovered continuation branches and provenance                                  |
| `gaps`             | Uncovered or weakly covered windows after recovery and retries                  |
| `coverage_summary` | Parameter and geometry coverage diagnostics                                     |
| `diagnostics`      | Feature flags, recon calibration, seed reuse, branch switching, adaptive recon, and cache metadata |

## Continuous-time systems

Continuous systems operate through Poincare return maps. A system carries:

- full ODE dimension;
- section condition and crossing direction;
- projected section coordinates used as the map state;
- default initial state and parameter vector when available.

Example:

```julia
vilnius = vilnius_oscillator()

branch = continuation_branch(vilnius, ContinuationConfig(
    p_min=0.05,
    p_max=0.4,
    ds=0.002,
    dsmax=0.008,
    ode_jacobian_method=:variational,
); params=[0.105, 35.0])
```

## Basins of attraction

Basins classify an initial-condition grid at one fixed parameter value.

```julia
basins = basins_of_attraction(henon_map(), BasinsConfig(
    bif_param=1.2,
    max_period=8,
    precision=1e-4,
    iterations=600,
    x_min=-2.0,
    x_max=2.0,
    x_steps=100,
    y_min=-1.0,
    y_max=1.0,
    y_steps=100,
    fixed_params=[1.2, 0.3],
))

plot_basins(basins)
```

Cells hold the detected period, `0` where none was found up to `max_period`, and `-1` where the orbit diverged (set `divergence_cutoff` to stop diverging orbits early; by default only non-finite states count). `plot_basins` draws diverged cells in their own color.

For higher-dimensional systems, use `x_index`, `y_index`, and `ic_template` to choose which state dimensions the grid varies.

`BasinsResult` now keeps the chosen `x_index`, `y_index`, and resolved `ic_template` so saved results preserve the slice-plane definition that produced the heatmap.

## Two-parameter bifurcation map

```julia
map = bifurcation_map(henon_map(), BifurcationMapConfig(
    a_min=0.0,
    a_max=1.4,
    a_steps=80,
    b_min=0.0,
    b_max=0.35,
    b_steps=80,
    a_index=1,
    b_index=2,
    max_period=8,
    precision=1e-3,
    iterations=400,
    base_params=[1.0, 0.3],
))

plot_bifurcation_map(map)
```

The public `BifurcationMapResult.periodicity` matrix preserves the historical convention that `0` means "no finite period detected." When `lyapunov_enabled=true`, the same result also carries a first-class `LyapunovFieldResult` layer:

```julia
map = bifurcation_map(ikeda_map(), BifurcationMapConfig(
    a_min=0.75, a_max=0.95, a_steps=80,
    b_min=5.0, b_max=8.0, b_steps=80,
    a_index=1,
    b_index=3,
    base_params=[0.82, 0.4, 6.0],
    iterations=240,
    max_period=8,
    lyapunov_enabled=true,
    lyapunov_iterations=96,
))

field = lyapunov_field(map)
plot_lyapunov_field(field; zero_contour=true)
```

The sweep functions also return a diagnostics dict with richer information — status, closure
confidence, Lyapunov estimates, multistability, adaptive refinement, and neighbor-seed traversal
metadata (e.g. `bifurcation_map` via the lower-level `DynamicsKit._bifurcation_map`, which returns
`(result, diagnostics)`).

## Adaptive bifurcation map

`adaptive_bifurcation_map` runs a coarse uniform sweep then applies dyadic (quadtree) subdivision at classification boundaries under a strict total-evaluation budget:

```julia
result = adaptive_bifurcation_map(henon_map(),
    BifurcationMapConfig(
        a_min=0.0, a_max=1.4, a_steps=20,
        b_min=0.0, b_max=0.35, b_steps=20,
        a_index=1, b_index=2,
        max_period=8, iterations=400, precision=1e-3,
        base_params=[1.0, 0.3],
    ),
    AdaptiveMapConfig(total_budget=2000, max_depth=4);
    initial_point=[0.1, 0.1],
)
```

`coarse_config.reuse_neighbor_seeds` must be `false` (fixed-seed traversal is required for deterministic, topology-independent results).
`AdaptiveMapConfig.max_depth` is bounded to `0:30` to keep dyadic lattice arithmetic in a safe integer range.

`adaptive_map_summary(result)` returns a NamedTuple with provenance including `budget_used`, `budget_exhausted`, `uninspected_cell_count`, `coarse_evaluations`, `refinement_evaluations`, `flagged_cells`, `split_cells`, `max_depth_reached`, `boundary_segment_count`, and `boundary_length`. `uninspected_cell_count` counts uniform-corner `:uninspected` leaf cells (center unevaluated due to budget or max-depth limits); `budget_exhausted` is only about budget-limited eligible work. See `docs/analysis-methods.md` for the full field reference and serialization API.

## Optional GPU acceleration

`bifurcation_map`, `lyapunov_field`, and `basins_of_attraction` accept a `backend::ComputeBackend`
keyword (default `CPUBackend()`, i.e. the existing threaded pure-Julia sweep — passing it explicitly
carries no extra overhead). `AutoBackend()` uses a GPU if one is loaded and available, otherwise runs on
the CPU; it never errors due to device unavailability. `GPUBackend(vendor::Symbol)` (or the
`gpu_backend(vendor)` convenience constructor) explicitly requests a vendor (e.g. `:cuda`, `:amdgpu`) —
unlike `AutoBackend`, an unavailable or ineligible explicit request always raises a clear
`ArgumentError` rather than silently falling back to the CPU. Query availability with
`gpu_backend_available(vendor)` / `available_gpu_backends()`.

```julia
using DynamicsKit
map = bifurcation_map(henon_map(), BifurcationMapConfig(...); backend=auto_backend())
map.compute_backend   # :cpu, or the GPU vendor that actually ran the sweep
```

GPU eligibility for the **`DiscreteMap`** sweeps (the embarrassingly parallel,
cell-independent case):

- `BifurcationMapConfig(reuse_neighbor_seeds=false, ...)` (the `:fixed` seed mode) — the neighbour-seeded
  modes are traversal-dependent (each cell's initial condition is the previous cell's final state in
  serpentine order), so they are not cell-independent and stay CPU-only.
- No switching events, no `multistability_initial_points`, no `a_linked_param_indices` /
  `b_linked_param_indices` — these require per-cell `Dict`/multi-seed bookkeeping not (yet) written in a
  GPU-safe non-allocating form.
- `basins_of_attraction(sys::DiscreteMap, ...)` has none of the above restrictions (always eligible).

**`ContinuousODE` sweeps are also GPU-accelerated** (`bifurcation_map`, `basins_of_attraction`) via
DiffEqGPU's `EnsembleGPUKernel`; see "Continuous-time (`ContinuousODE`) GPU sweeps" below for the
additional eligibility rules (GPU out-of-place RHS, Lyapunov disabled, precision floor) and the narrow
continuous-Lyapunov exclusion.

An explicit `GPUBackend` on an ineligible call raises a clear `ArgumentError` naming the unmet
requirement; `AutoBackend` silently runs on the CPU instead. The `cells=` sweep-cache hook (`MapCellGrid`
/ `LyapunovCellGrid` / `BasinsCellGrid`) works the same way regardless of backend: pre-seeded/known cells
are skipped and the grid is written back in place.

**Vendor packages are weak dependencies (package extensions).** Loading `DynamicsKit` includes the
vendor-neutral `KernelAbstractions` / `DiffEqGPU` infrastructure, but does not install or load CUDA,
ROCm, or other device runtimes and binaries. `] add CUDA` / `] add AMDGPU` and `using CUDA` (etc.) in
the same session is what makes that vendor available. `DynamicsKit` ships extensions for the
FP64-capable vendors — `DynamicsKitCUDAExt`
(`:cuda`) and `DynamicsKitAMDGPUExt` (`:amdgpu`) — which register the vendor as available whenever its
package reports a functional device (`CUDA.functional()` / `AMDGPU.functional()`) and hand back the
matching `KernelAbstractions` backend (`CUDA.CUDABackend()` / `AMDGPU.ROCBackend()`) used by *both* the
discrete `KernelAbstractions` kernels and the continuous DiffEqGPU `EnsembleGPUKernel` path. These
extensions are dormant until the vendor package is loaded. The CUDA path has been exercised on a
physical NVIDIA RTX 4090 with CUDA.jl 6.2.1 under Julia 1.11.9: eligible discrete
`bifurcation_map`/`basins_of_attraction` sweeps and continuous Rössler map/basin sweeps reported
`compute_backend == :cuda` and matched their CPU periodicity matrices exactly. Standalone discrete
`lyapunov_field` was also exercised physically with exponent, classification/estimation-code, and
sample-count parity. AMDGPU remains hardware-unvalidated; its device-gated tests run only when a
functional ROCm device is present. See `docs/validation.md` and `docs/benchmarks.md` for the validation
scope, performance boundaries, and reproducible benchmark command. The kernels are written against the vendor-agnostic
`KernelAbstractions.jl` / `DiffEqGPU.jl` (lightweight, CPU-capable dependencies with no GPU stack of
their own), so a new vendor is a small extension following `ext/DynamicsKitCUDAExt.jl`'s pattern, not a
rewrite of the kernels.

**Apple/Metal is a recognized vendor that is permanently disqualified, not just "not installed".** Metal
GPUs have no double-precision (Float64) hardware support at all (Metal Shading Language has no `double`
type), and this library's period/Lyapunov closure tolerances are specified and validated in Float64;
silently downgrading to Float32 would change classification results near regime boundaries, which is
exactly the misleading/"scientifically weak" GPU toggle this feature must not ship. `using Metal` loads
`DynamicsKitMetalExt`, so `:metal` appears in the probed vendor set, but `gpu_backend_available(:metal)`
always reports `false` and an explicit `gpu_backend(:metal)` request raises an `ArgumentError` naming
this exact reason — never a silent CPU fallback and never a silent precision downgrade.

### Continuous-time (`ContinuousODE`) GPU sweeps

`bifurcation_map` and `basins_of_attraction` for `sys::ContinuousODE` are GPU-accelerated through
DiffEqGPU's `EnsembleGPUKernel`, running the **same** adaptive Poincaré-return method the CPU path uses
— GPU `Tsit5` adaptive integration, a directional section `ContinuousCallback` (`RightRootFind`),
warmup/min-crossing handling, termination after the required crossings, and Float64 closure-based
period detection — distributed over an ensemble of independent per-cell trajectories. It is **not** a
fixed-step or Float32 reimplementation. The branchy, variable-length detector is made kernel-uniform by
carrying a fixed-capacity *augmented state* per trajectory whose extra slots are the running detector
registers (crossing count, base point, min-closure error/period/threshold, detected period, status,
last-crossing point); the directional callback runs the exact CPU `on_crossing!` logic on those slots
and calls `terminate!` per trajectory. The physical result read back from the terminal augmented state
flows through the *same* recorders as the CPU sweep, so the two agree beyond integration tolerance.

Continuous GPU eligibility, in addition to the same structural rules as the discrete map
(`bifurcation_map`: fixed-seed, no switching/multistability/linked params) requires:

- **A GPU out-of-place StaticArray right-hand side on the system** (`has_continuous_gpu_rhs`). Built-in
  continuous systems (Rössler, Vilnius, the Colpitts family, the memristive diode bridge) provide a
  native out-of-place `(u::SVector, p, t) -> SVector` alongside their in-place RHS — the in-place form
  stays the zero-overhead CPU hot-loop path; the out-of-place form is what `EnsembleGPUKernel` requires.
  Imported/user systems that supply only an in-place RHS are GPU-ineligible (never silently downgraded).
- **Lyapunov diagnostics disabled** for `bifurcation_map` (see the Lyapunov exclusion below).
- **A closure `precision` no tighter than the GPU section-crossing localization floor**
  (`100·eps(Float32) ≈ 1.19e-5`). DiffEqGPU localizes the Poincaré crossing with this fixed root-find
  tolerance (from `convert(GPUContinuousCallback, ::ContinuousCallback)`); a closure tolerance tighter
  than the localization itself cannot be guaranteed to match the CPU path, so such calls are rejected
  (explicit `GPUBackend`) or fall back to the CPU (`AutoBackend`) — never run with a silently weaker
  localization. The value is recorded on GPU-computed diagnostics as `gpuRootfindAbstol`, and the
  configured `precision`/solver as `closurePrecision` / `gpuSolver` provenance.

On CUDA, the extension raises the process-local CUDA device malloc heap to at least 256 MiB before a
continuous DiffEqGPU ensemble launch. DiffEqGPU's adaptive per-trajectory integrators use dynamic
device memory, and the CUDA driver's 8 MiB default can be exhausted by moderate operating-map grids
despite ample ordinary VRAM. Override the minimum with `DYNAMICSKIT_CUDA_HEAP_MB` (a positive integer,
at most 16384 MiB) before starting Julia. This setting is CUDA-context-local and does not affect the
discrete KernelAbstractions kernels. Lower values may make continuous sweeps fail with a device-heap
allocation error; larger values reserve more of the device context's memory budget.

Scientific parity: classifications are **exact** on robustly-classified fixtures (e.g. Rössler's
period-doubling cascade) and match across a full representative grid given an adequate transient. In
deep-chaos cells a *near-threshold* closure (period ≈ `max_period`) can flip between a marginal period
and aperiodic because the exact integer period there is itself sensitive to integrator-path differences
between CPU `Tsit5` and GPU `Tsit5`; this is inherent sensitive dependence, not a GPU defect, and shrinks
as the transient grows.

**The continuous Lyapunov field (variational method) is GPU-accelerated for built-in systems.** For `sys::ContinuousODE` with `lyapunov_method=:auto` (the default, resolved to `:variational`), each GPU trajectory carries an augmented `SVector{2D+6}` state (physical state + tangent vector + accumulation registers). The crossing callback applies the return-time correction and renormalizes the tangent in-kernel. Eligibility requires the system to supply an out-of-place `SVector` RHS (`has_continuous_gpu_rhs`) and a non-empty constant section normal (`sys.section.constant_normal`) — all built-in continuous systems provide both; user-defined systems that supply only an in-place RHS or lack a constant section normal automatically fall back to the CPU with `AutoBackend()`, or raise a clear error with an explicit `GPUBackend`.

The explicit `:two_trajectory` method is always CPU-only (it is a coupled computation where two neighbouring trajectories reach the section at different times, not an independent-ensemble workload); an explicit `GPUBackend` with `lyapunov_method=:two_trajectory` raises an `ArgumentError`.

**`ContinuousODE` continuation** (`continuation_branch`, `continuation_atlas`, ...) is likewise not
GPU-accelerated: pseudo-arclength path-following is inherently sequential (each point depends on the
previous one), so there is no cell-independent work to distribute; `BifurcationKit.jl` itself supports
GPU-resident state arrays for large PDE-discretization problems, which does not apply to this library's
small ODE/map state vectors. The Monte-Carlo tolerance/regime-boundary fields
(`tolerance_regime_map`, `regime_boundary_distances`) are also CPU-only: they classify already-computed
grid samples by nearest-cell lookup into a `Dict`-keyed, runtime-discovered set of regime labels, so the
per-sample cost is dominated by branching/hash lookups rather than floating-point throughput, and the
output layout is not GPU-kernel-representable without a larger data-structure rewrite than the modest
gain would justify — advertising ODE acceleration there would be misleading.

### Supported vs ineligible GPU matrix

| Analysis (system) | GPU | Notes |
| --- | --- | --- |
| `bifurcation_map` (`DiscreteMap`) | ✅; CUDA-validated | fixed-seed, no switching/multistability/linked params; exact CPU/CUDA parity measured on physical hardware. With Lyapunov enabled, CUDA parity covers the two-trajectory estimator only; the tangent-map kernel is validated on the KernelAbstractions CPU backend. |
| `lyapunov_field` (`DiscreteMap`) | ✅; two-trajectory CUDA-validated | no linked params; exponent/status/sample parity and acceleration measured on physical hardware for the two-trajectory estimator; the tangent-map kernel is validated on the KernelAbstractions CPU backend and awaits CUDA validation |
| `basins_of_attraction` (`DiscreteMap`) | ✅; CUDA-validated | always eligible; exact CPU/CUDA parity measured on physical hardware |
| `bifurcation_map` (`ContinuousODE`) | ✅; CUDA-validated | fixed-seed, Lyapunov off, GPU RHS, `precision ≥ 1.19e-5`; exact Rössler CPU/CUDA parity measured on physical hardware |
| `basins_of_attraction` (`ContinuousODE`) | ✅; CUDA-validated | GPU RHS, `precision ≥ 1.19e-5`; exact Rössler CPU/CUDA parity measured on physical hardware |
| `brute_force_diagram` (`ContinuousODE`) | ❌ | returns a variable-size cloud of retained crossings per parameter, not the fixed-size per-trajectory summary supported by the current GPU path — CPU-only |
| `lyapunov_field` (`ContinuousODE`) | ✅ variational; ❌ two-trajectory | variational: GPU RHS + constant section normal required; built-in systems provide both. Two-trajectory (`:two_trajectory`) is CPU-only (coupled computation). |
| continuation / atlas | ❌ | inherently sequential (no cell-independent work) |
| `tolerance_regime_map` / `regime_boundary_distances` | ❌ | post-processing classification, not ODE integration |

## Phase portrait

```julia
portrait = phase_portrait(rossler_oscillator(), PhasePortraitConfig(
    time_start=0.0,
    time_stop=300.0,
    tail_fraction=0.5,
    poincare_crossings=80,
); params=[0.2, 0.2, 5.7])

plot_phase_portrait(portrait)
```

Phase portraits are for ODE systems. They keep a trajectory tail plus Poincare crossings.

## Power spectrum

Power spectra are ODE-only and compute a one-sided FFT from a uniformly sampled trajectory tail.

```julia
spectrum = power_spectrum(rossler_oscillator(), PowerSpectrumConfig(
    time_stop=300.0,
    dt=0.05,
    tail_fraction=0.5,
    window=:hann,
    state_index=1,
); params=[0.2, 0.2, 5.7])

plot_power_spectrum(spectrum)
```

`PowerSpectrumResult` stores the retained time tail, sampled signal, one-sided frequency grid, power vector, analyzed state index, and parameter vector.

## Plot composition helpers

The plotting layer now includes small composition helpers for figure assembly:

```julia
left = plot_lyapunov_diagram(henon_lyap)
right = plot_codim2(curve)

plot_seed_pair_composite(left, right)
plot_panel_grid([left, right, left, right]; layout=(2, 2))
```

Use `plot_overlay_heatmap(base, curves)` when you want to reuse an existing heatmap base (`LyapunovFieldResult`, `BifurcationMapResult`, or a prebuilt `Plots.Plot`) and overlay one or more codim-2 curves.

## Save and load results

```julia
save_result("henon_bf.jld2", bf)
loaded = load_result("henon_bf.jld2")
```

Supported result types include `BruteForceResult`, `LyapunovDiagramResult`, `LyapunovSpectrumResult`, `BasinsResult`, `LyapunovFieldResult`, `BifurcationMapResult`, `PhasePortraitResult`, `PowerSpectrumResult`, `Codim2CurveResult`, `BranchResult`, and aggregate result objects.

For a portable **JSON-plain** form (e.g. to embed a result in an HTTP payload or a non-JLD2 store)
the result types also have dict serializers — `serialize_bruteforce_result` / `serialize_branch_result`
/ `serialize_atlas_result` (and their `deserialize_*` inverses). Because the atlas payload does not
duplicate its reconnaissance sweep, restore it with
`deserialize_atlas_result(data; brute_force=restored_brute_force)`. Branch points are serialized
columnar so no fragile `BifurcationKit` internals are persisted.

## Integration API: kernels, effective settings, and diagnostics

These are for callers that drive the analyses programmatically and need more than the headline result
(the browser workbench is the primary consumer; scripted pipelines may want them too).

- **`bifurcation_map_kernel(sys, config; initial_point=nothing, cells=nothing[, solver, reltol, abstol])`**
  — like `bifurcation_map` but returns `(result, diagnostics::Dict)` and accepts a pre-seeded
  `cells::MapCellGrid` so a cache layer can compute only the unknown cells. The public `bifurcation_map`
  deliberately drops the diagnostics; `lyapunov_field` / `basins_of_attraction` already accept `cells=`
  directly, so only the map sweep needs a separate kernel entry point.

- **`map_effective_settings(config; na, nb, full_transient)`** — resolves a `BifurcationMapConfig` into
  the derived settings a sweep actually runs with, in one call:
  `(; seed_mode, lyapunov_enabled, lyapunov_iterations, lyapunov_transient, multistability_enabled,
  transient_budget, neighbor_transient, tile_sizes, tile_count)`. `na`/`nb` (grid dimensions, default
  the config's own) only affect `tile_sizes`/`tile_count`.

- **Diagnostics producers** — the summary dicts the map kernel and atlas assemble, exposed so a consumer
  can build the same payloads from raw data it already holds:
  `map_status_code`, `map_status_label`, `map_lyapunov_diagnostics`, `map_neighbor_seed_diagnostics`, `poincare_crossing_diagnostics_summary`,
  and `orbit_geometry_summary`. Each returns a JSON-plain `Dict`. (These are the library's own
  diagnostics format — the same dicts appear in the kernel's returned `diagnostics`.)

- **Result/branch accessors** — `branch_points(result)`, `trim_branch_to_period`,
  `collect_distinct_period_branches`, `branch_stability`, `branches_for_skeleton_param`,
  `is_duplicate_branch`, `poincare_projected`, `splice_refined_continuous_branches`; system accessors
  `state_dim(sys)` and `switching_events(sys)`; and the trace-data helpers behind the Plots recipes
  (`branch_plot_traces`, `resolve_plot_params`, `branch_point_state`, `orbit_phase_alignment_shift`,
  `phase_jump_break_indices`, `trace_breaks`, `codim2_curve_label`, `codim2_valid_runs`).

- **Flow-side nonsmooth diagnostics** — `filippov_guard_diagnostic`,
  `filippov_grazing_points`, `filippov_grazing_locus`, and
  `filippov_sliding_segments` expose the `SwitchingEvent` guard derivatives,
  grazing points/loci, and one-sided sliding classification for continuous flows.

## Adding a system in code

Discrete map:

```julia
using StaticArrays
using DynamicsKit

logistic = DiscreteMap(
    (x, p) -> SVector(p[1] * x[1] * (1 - x[1])),
    1,
    [:r],
    "Logistic map",
)
```

Continuous ODE:

```julia
using DynamicsKit

function lorenz!(du, u, p, t)
    du[1] = 10 * (u[2] - u[1])
    du[2] = u[1] * (p[1] - u[3]) - u[2]
    du[3] = u[1] * u[2] - 8 / 3 * u[3]
    return nothing
end

section = PoincareSection((u, t, integrator) -> u[3] - 165;
    direction=:down,
    projection=[1, 2],
    template=[0.0, 0.0, 165.0],
)

lorenz = ContinuousODE(lorenz!, 3, section, [:rho], "Lorenz system";
    tspan_hint=1.0,
    default_initial_state=[10.0, 10.0, 165.0],
    default_params=[160.0],
)
```

## Switching-map generator (piecewise-linear circuits)

`switching_map` constructs a `DiscreteMap` from a `SwitchingCircuitDescription` — an ordered
list of `AffineModeSpec` values plus a clock period — without hand-deriving the period-advance map:

```julia
using DynamicsKit, StaticArrays

# ── Built-in descriptions ─────────────────────────────────────────────────────
sys_buck  = switching_map(buck_converter_description())   # identical to buck_converter()
sys_boost = switching_map(boost_converter_description())  # identical to boost_converter()
sys_cuk   = cuk_converter()
sys_sepic = sepic_converter()

# ── Custom two-mode affine circuit ────────────────────────────────────────────
# Diagonal A in each mode; equilibria known analytically.
A1 = SMatrix{2,2}(-1.0, 0.0, 0.0, -2.0)   # mode 1: diag(-1,-2)
b1 = SVector(1.0, 2.0)                      # equilibrium (1,1)
A2 = SMatrix{2,2}(-2.0, 0.0, 0.0, -1.0)   # mode 2: diag(-2,-1)
b2 = SVector(2.0, 1.0)                      # equilibrium (1,1)
T  = 0.5

# Mode 1 runs for 0.3 s then mode 2 consumes the rest.
mode1 = AffineModeSpec(A1, b1; duration=(x, p) -> 0.3)
mode2 = AffineModeSpec(A2, b2)   # final mode: duration = nothing

desc = SwitchingCircuitDescription((mode1, mode2), T;
    param_names=[:dummy], name="Custom 2-mode circuit")
sys  = switching_map(desc)
```

`AffineModeSpec` accepts constant or parameter-dependent `A` and `b`:

```julia
# Parameter-dependent: R = p[3], C fixed
A_off = p -> SMatrix{2,2}(-1/(p[3]*C), -1/L, 1/C, 0.0)
b_off = p -> SVector(0.0, E/L)
mode_off = AffineModeSpec(A_off, b_off)
```

For descriptions whose matrices and vectors are all parameter-dependent callables, pass
`state_dim` to `SwitchingCircuitDescription`; otherwise the dimension is inferred from the constant
mode data. Affine mode flows use an augmented Duhamel matrix exponential, so singular and defective
matrices are handled without a special equilibrium solve.

The optional `boundary` keyword enforces an exact switching condition at the end of an intermediate
mode — for example, forcing the inductor current to `Iref`:

```julia
mode_on = AffineModeSpec(A, b_on;
    duration = (x, p) -> L * (p[1] - x[2]) / (p[2] - x[1]),
    boundary = (x_flow, p) -> SVector(x_flow[1], p[1]))  # keep V, set I = Iref
```

The generated map is **ForwardDiff-compatible** away from switching borders:

```julia
using ForwardDiff
x0 = SVector(5.0, 0.5); p0 = [0.8, 10.0]
Jx = ForwardDiff.jacobian(x -> sys_buck.f(x, p0), x0)
Jp = ForwardDiff.jacobian(p -> sys_buck.f(x0, p),  p0)
```

**Scope:** 2-D state (voltage, current). Handles under-, over-, and critically-damped circuit
matrices uniformly, and singular `A` matrices (boost ON stage, one zero eigenvalue).
