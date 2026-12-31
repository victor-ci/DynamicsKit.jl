# Analysis methods

> The [documentation site](https://victor-ci.github.io/DynamicsKit.jl/dev/) is replacing this guide. Where the two
> differ, the reference on the site is correct.

DynamicsKit provides complementary methods. They answer different scientific questions and should often be compared rather than treated as replacements for one another.

## Method selection

| Question | Method |
| --- | --- |
| What attractor do I observe from this initial condition as one parameter changes? | Brute-force diagram |
| Where are periodic solution branches, including unstable branches? | Continuation |
| Where is a whole periodic orbit and its period along a branch? | Collocation periodic-orbit continuation |
| I do not know where the periodic windows are. | Automatic continuation atlas |
| Which periodic orbits exist at one parameter value? | Periodic skeleton |
| Which attractor is reached from each initial condition? | Basins of attraction |
| What happens across two parameters? | 2D bifurcation map |
| What fraction of circuits meets a requirement, given the tolerances of their parts? | Circuit Monte Carlo |
| How wide may the part tolerances be? | Widest acceptable tolerances |
| Does a working circuit keep working when its temperature changes or its parts age? | Drift with temperature and ageing |
| Which robust-chaos regions survive plane-level counter-evidence checks? | Robust-chaos region certificate |
| Where does a continuation bifurcation boundary bend across two parameters? | Codimension-2 curve |
| Where are fold / flip / Neimark-Sacker points and what is their local criticality? | Map special points + normal forms |
| How does the largest Lyapunov exponent vary along one parameter? | Lyapunov diagram |
| What is the full Lyapunov spectrum at one operating point? | Lyapunov spectrum |
| What frequencies dominate an ODE regime? | Power spectrum |
| What does the ODE trajectory look like in time/state space? | Phase portrait |
| Which component parameter values produce robust chaos in a target band? | Chaos-source inverse design |
| A branch/window needs more local detail. | Atlas preview/apply refinement or direct branch refinement |

## Brute-force bifurcation diagram

Function:

```julia
brute_force_diagram(sys, config; kwargs...)
```

Configuration:

| Field | Meaning |
| --- | --- |
| `param_min`, `param_max` | Sweep interval |
| `param_steps` | Number of intervals; output samples include `param_steps + 1` parameter values |
| `iterations` | Total iterates or Poincare crossings requested per parameter value |
| `transient` | Number of initial iterates/crossings discarded |
| `param_index` | Swept parameter index |
| `fixed_params` | Full base parameter vector |
| `linked_param_indices` | Additional parameter slots set to the swept value |
| `min_crossing_time` | Continuous-time only: time after the start during which section crossings are ignored, if the start is not on the section; limited to 1 % of `tspan_hint` |

Discrete maps iterate `sys.f`. Continuous ODEs integrate to Poincare crossings. The result is a cloud of observed post-transient points, not a proof that all attractors or unstable orbits were found.

## Continuation

Functions:

```julia
continuation_branch(sys, config; kwargs...)
continuation_branch(sys, config, period; kwargs...)
continuation_branches(sys, config, periods; kwargs...)
```

Configuration highlights:

| Field | Meaning |
| --- | --- |
| `p_min`, `p_max` | Parameter bounds |
| `ds`, `dsmin`, `dsmax` | Pseudo-arclength step controls |
| `max_steps` | Step budget |
| `newton_tol`, `newton_max_iter` | Newton solve controls |
| `detect_bifurcation` | BifurcationKit detection level |
| `param_index`, `linked_param_indices` | Parameter injection controls |
| `a` | PALC step-adaptation aggressiveness |
| `detect_fold` | Whether folds/limit points are recorded |
| `save_sol_every_step` | Controls full solution storage for reseeding |
| `ode_jacobian_method` | `:finite_difference` or `:variational` for ODE Poincare maps |

Important optional keywords:

| Keyword | Purpose |
| --- | --- |
| `initial_point` | Seed point in map/Poincare coordinates |
| `params` | Base parameter vector |
| `reseed` | `ReseedConfig` for interior branch-death recovery |
| `trim_to_minimal_period` | Remove lower-period aliases from period-N continuation |
| `n_initial`, `search_min`, `search_max` | Skeleton search controls for auto-seeding |
| `solver`, `reltol`, `abstol` | ODE integration controls |

Continuation can trace unstable periodic orbits. It should be interpreted together with residual, multiplier, and special-point diagnostics.

## Collocation periodic-orbit continuation

Function:

```julia
continuation_orbit_collocation(sys::ContinuousODE, config::CollocationConfig; period, params, initial_point, kwargs...)
```

An alternative to the default Poincaré return-map shooting for continuous-time systems.
Rather than continuing a fixed point of the return map, the whole time-parameterized
orbit and its period are continued as a boundary-value problem via orthogonal
collocation (BifurcationKit). Shooting stays the library default; collocation is offered
for orbits where the return-map formulation is poorly conditioned and for cross-checking
the shooting branches. A seed orbit is located near the base parameter by settling onto
the attractor and reading one cycle off a section crossing. Autonomous flows only: the
vector field is evaluated with `t` frozen at 0.

`CollocationConfig` wraps a `ContinuationConfig` (for `param_index`, `p_min`/`p_max`,
step controls, `newton_tol`, `a`, `linked_param_indices`) plus:

| Field | Meaning |
| --- | --- |
| `ntst` | Collocation mesh intervals |
| `m` | Polynomial degree per interval |
| `mesh_adapt` | Enable BifurcationKit mesh adaptation |
| `newton_max_iter` | Orbit-corrector Newton budget (collocation's first correction is heavier than shooting's) |
| `settle_time` | Flow time to settle onto the attractor before seeding |
| `seed_span_factor` | Cycles integrated for the collocation initial guess |
| `optimal_period` | Refine the seed period around the estimate |
| `bothside` | Continue in both parameter directions from the seed |

`OrbitBranchResult` carries the periodic-orbit `ContResult` and the collocation problem.
Accessors decode it: `orbit_branch_parameters`, `orbit_branch_periods`,
`orbit_branch_amplitude(result; state_index)`, and `orbit_branch_orbit(result, i)` (time
grid + `dim × L` state samples of the `i`-th orbit). Stability is reported through the
return-map monodromy (the nontrivial Floquet multipliers) via
`orbit_branch_multipliers(result, sys, i; ...)` and `orbit_branch_stability(result, sys, i; ...)`,
computed with the same variational machinery as the shooting branches — BifurcationKit's
collocation-Floquet eigenvalues are not used because their largest-magnitude entries are
dominated by spurious discretization modes.

## Map special points and normal forms

Function:

```julia
map_special_points(sys, branch::BranchResult, base_params; detect=[:pd, :fold, :ns], kwargs...)
map_normal_form(sys, kind, state, params; period=1, kwargs...)
```

Continuous-system coefficients use an adaptive centered-difference sequence (initial
step `normal_form_fd_step=3e-3`) and are returned only when three successive steps agree
in sign, classification, and scale. Unstable steps produce `status=:fd_step_unstable`
with no coefficient. Simultaneous NS eigenpairs remain separate special points and
produce `status=:multiple_critical_pairs` rather than a simple-NS coefficient.

Locates period-doubling (`:pd`), fold (`:fold`), and Neimark-Sacker (`:ns`) special points on a continued map or
Poincaré return-map branch. BifurcationKit assesses special points with the equilibrium
convention `Re(λ) < 0` on the residual `F = Π^p(x) − x`; since a map multiplier is
`μ = λ + 1`, a period-doubling (`μ → −1`) never crosses the imaginary axis and is **missed**
(folds, `μ → +1`, are caught). This routine instead uses test functions on the
return-map multipliers,

- fold: `∏ᵢ(μᵢ − 1) = det(J − I)`,
- flip: `∏ᵢ(μᵢ + 1) = det(J + I)`,
- Neimark-Sacker: `|μ_c| - 1` for a tracked non-real conjugate pair,

whose sign changes mark a real multiplier crossing +1 or −1 (a complex-conjugate pair
contributes a non-negative factor, so Neimark-Sacker crossings do not produce false
fold/flip positives). Each detected sign change is refined by bisection in the arclength fraction
between the two bracketing branch points, re-solving the fixed point at each trial (robust
at folds, where the parameter is not monotonic).

Each returned `MapSpecialPoint` carries `kind`, `param`, the fixed-point `state`, the
`multipliers`, the `critical_multiplier`, the test value, a `converged` flag, and an
optional `MapNormalForm` attached by default. The normal form uses the standard
Kuznetsov/MATCONT map convention and reports coefficient `b`, `c`, or `d` plus an
explicit criticality/status. On the Hénon map the located period-1 flip (a = 0.3675) and fold (a = −0.1225) match
their closed-form values; on the peak-current-mode boost converter the subharmonic
period-doubling is recovered where BifurcationKit's own `.specialpoint` list has none.

## Codim-2 organising points along loci

Function:

```julia
codim2_special_points(sys, result::Codim2ContinuationResult; detect=(...), kwargs...)
    -> Vector{Codim2SpecialPoint}
codim2_normal_form(sys, kind, state, params; kwargs...)
    -> Codim2NormalForm
```

Runs a test-function pass over an existing `Codim2ContinuationResult` produced by
`engine=:defining_system` to detect and locate the organising codimension-2 points.
Returns a `Vector{Codim2SpecialPoint}` sorted by `(kind, secondary_param, primary_param)` and
deduplicated within configurable proximity tolerances.

Supported kinds and applicable loci:

| Kind | Locus | Test function | Codim-2 reduction | Needs `base_params` |
| --- | --- | --- | --- | --- |
| `:cusp` | `:fold` | Sign change / vanishing of fold normal-form coefficient `b` at locus samples | cubic cusp coefficient `cusp_cubic` for `F^N-I` | yes |
| `:generalized_flip` | `:pd` | Sign change of flip normal-form coefficient `c` at locus samples | scalar fifth-order `second_flip` coefficient at the degenerate flip | yes |
| `:fold_flip` | `:pd` / `:fold` | Sign change of complementary multiplier determinant | nearest `fold_gap` and `flip_gap` nondegeneracy checks | no (needs `curve_diagnostics`) |
| `:resonance_1_1` | `:ns` | `sin(θ/2)` crossing zero (θ = 2πk) | unit-circle and angle-gap nondegeneracy checks | no |
| `:resonance_1_2` | `:ns` | `cos(θ/2)` crossing zero (θ = π+2πk) | unit-circle and angle-gap nondegeneracy checks | no |
| `:bautin` | `:ns` | Sign change of NS normal-form coefficient `d` at locus samples | radial second-Lyapunov (`second_lyapunov`) coefficient | yes |

Each `Codim2SpecialPoint` carries `kind`, `locus_kind`, `primary_param`, `secondary_param`,
`state`, `multipliers` (empty when `curve_diagnostics=false`), `test_value`, `period`,
`converged`, `status` (`:interpolated`, `:sampled`, or `:unavailable`), an optional
`MapNormalForm` used by coefficient detectors, and an optional `Codim2NormalForm`.
The JSON-plain special-point serializer writes `codim2-special-point-v2` and still
reads v1 payloads that predate `codim2NormalForm`.

Resonance test functions: `sin(θ/2)` (1:1) and `cos(θ/2)` (1:2) respect unwrapped angle
periodicity, correctly detect crossings at ±2π and ±π, and do not produce cross-contamination
between the two resonances.

Cusp detection evaluates the fold normal-form coefficient `b = 1/2<p,B(q,q)>` at each locus
sample (via `map_normal_form(:fold)`); a cusp is where `b` crosses/vanishes, not where the
fold locus turns in a chosen parameter (turning is coordinate-dependent and routinely occurs
with `b ≠ 0`).  `b`'s sign is orientation-dependent while `|b|` is not, so a sample with
`|b| ≤ test_tolerance` is reported `:sampled` with its actual (degenerate) `MapNormalForm`,
and an interpolated `b` sign change is accepted only when finite outer samples establish strict
descent in `|b|` into both sides of the bracket — a conservative continuity guard against
spurious eigenvector-orientation flips. Flat-magnitude sign flips are rejected. The first and last
sample pairs are also rejected because one missing outer neighbour prevents establishing two-sided
descent. A cusp in either edge bracket is detected only if a sampled value satisfies
`|b| ≤ test_tolerance`; if a cusp is suspected near a locus endpoint, extend the continuation range
so the sign-change bracket has outer neighbours.

Conservative location: a sample whose scalar test magnitude is within `test_tolerance`
(default `1e-5`) is returned with `status=:sampled`; otherwise sign-change brackets are
returned with `status=:interpolated`. Coefficient-zero detections (`:cusp`, `:generalized_flip`,
`:bautin`) evaluate the normal form at discrete locus samples, then interpolate the zero location.
The resulting `Codim2SpecialPoint` carries `normal_form=nothing` — attaching the nearest
bracketing sample's nonzero-coefficient form to the coefficient-zero point would be
scientifically misleading.  All interpolated points carry `converged=false`.

`codim2_normal_form` evaluates the local reduction at the returned point. Its result
stores paired `coefficient_names` / `coefficients`, `criticality`, `status`, and the
formula convention. `status=:ok` means the relevant nondegeneracy checks passed;
`status=:degenerate` means the reduced quantity was computed but fell below the
coefficient tolerance; unavailable states such as `:not_critical`, `:near_singular`,
`:critical_eigenvector_unavailable`, `:strong_resonance`, and
`:multipliers_unavailable` are reported explicitly. Interpolated points are not
Newton-polished back to the exact codim-2 equations, so their codim-2 form can
honestly be unavailable when the interpolated state is not critical under the
chosen tolerances.

`ArgumentError` policy: if `:cusp`, `:generalized_flip`, or `:bautin` is **explicitly** listed in
`detect` on an applicable locus (`:fold`, `:pd`, or `:ns` respectively) but `base_params` /
parameter indices are absent, an `ArgumentError` is raised.  The default `detect=nothing` (all
kinds) silently skips coefficient detectors that lack parameter information, so it works on any
locus without requiring `base_params`.

`DiscreteMap` systems use nested ForwardDiff through fifth directional order for
the codim-2 scalar reductions. `ContinuousODE` systems use the same Poincare
return-map interface with guarded finite differences; if the finite-difference
window is unstable or a bordered solve is near-singular, the result is marked
unavailable rather than filled with a fabricated class.

Keyword arguments:
- `detect`: tuple/vector of kinds to detect, or `nothing` for all six (default).
- `base_params`, `param_index`, `second_param_index`: required for `:cusp`, `:generalized_flip`,
  and `:bautin` when those kinds are explicitly listed (see `ArgumentError` policy above).
- `linked_param_indices`, `second_linked_param_indices`: parameter slots linked to the primary / secondary axes.
- `duplicate_primary_tol`, `duplicate_secondary_tol`: proximity thresholds for deduplication (default `1e-7`).
- `test_tolerance`: absolute scalar-test threshold for accepting a sampled root (default `1e-5`).
- `normal_form_fd_step`, `solver`, `reltol`, `abstol`, `tmax`, `min_crossing_time`: normal-form evaluation controls.

## Border-collision classification (continuous piecewise-smooth maps)

Functions:

```julia
border_collision_classify(A_L, A_R; switching_normal=nothing, period=1, transversality=nothing, kwargs...)
border_collision_at_cycle(sys, cycle, params; period=nothing, param=NaN, events=switching_events(sys), kwargs...)
border_collision_points(sys, branch::BranchResult, base_params; events=switching_events(sys), kwargs...)
```

Classifies a border-collision bifurcation of a **continuous** piecewise-smooth map — a
fixed point or period-`q` cycle crossing a `SwitchingEvent` manifold — from the two
one-sided ordered `q`-return Jacobians `A_L` (guard-negative branch at the colliding
phase) and `A_R` (guard-positive branch), following the Feigin/Simpson/di Bernardo
determinant-sign theory:

- persistence vs nonsmooth fold: `sign(det(I − A_L)·det(I − A_R))` — `> 0` the cycle
  persists across the collision, `< 0` a nonsmooth fold (the cycle exists on one side
  only),
- companion `2q`-cycle creation: `sign(det(I + A_L)·det(I + A_R))` — `< 0` a companion
  `2q`-cycle is created.

The four generic scenarios are reported explicitly as `:persistence`,
`:nonsmooth_fold`, `:persistence_with_companion_cycle`, and
`:nonsmooth_fold_with_companion_cycle`. LU-derived determinant signs are the authoritative
classifier and avoid overflow/underflow in the verdict; the `σ₊`/`σ₋` counts (real eigenvalues above `+1` / below `−1`, since
`sign(det(I ∓ A)) = (−1)^σ` away from `±1` eigenvalues) are exported as tolerance-aware
diagnostics with a `sigma_reliable` flag. Genericity is decided from eigenvalue distance
to `±1`, not raw determinant magnitude. Stability is reported separately via the
one-sided and (for `status == :ok`) companion spectral radii; **no chaos, robust-chaos, period-adding, or
torus-creation verdict is ever inferred** from a spectral radius.

For a real period-`q` cycle (not a period-1 approximation) `border_collision_at_cycle`
reconstructs the orbit, evaluates every switching-guard component at every phase,
requires a single generic colliding phase, holds the other `q − 1` itinerary symbols
fixed, and assembles the two ordered `q`-return Jacobians that differ only at the
colliding phase. That phase's one-sided Jacobians use forced one-sided finite
differences (the base point is pushed strictly onto the target side and a Richardson
`δ`-refinement removes the leading bias — robust where branch selection invalidates
naive automatic differentiation at the border); interior phases use automatic
differentiation. `border_collision_points` detects crossings between adjacent
`BranchResult` points (a sign change of the signed nearest-border guard value),
refines each honestly in both the parameter and the periodic state by bisection with a
Newton re-solve of the period-`q` fixed point, deduplicates, and classifies.

Several details keep the classification sound on switched circuits. The colliding phase is
projected onto the switching manifold before its one-sided Jacobians are formed, because
the two branches' Jacobians are related by a rank-one jump only on the manifold itself;
any `δ` whose stencil falls on the wrong side of a curved guard is skipped. Bisection
continues to the resolution of the bracket. A midpoint solve counts only when it has the
true period, starts at the seeded phase and lies near the seed; a failed solve is
reseeded from the current bracket ends, and the branch endpoint nearer the border is
the fallback. A phase that lies on another of the system's borders at the collision is
accepted when the refinement brackets, from the widest to the tightest, agree on which
side of its own border it lies before and after the collision: it either touches that
border without crossing it, or crosses it together with the primary border. That phase
then contributes, to each return Jacobian, the one-sided Jacobian of the side it lies on
there;
when the sides cannot be established the point is reported as
`:multiple_border_phases`. When borders at two phases cross together, the return map
has a single switching manifold only in the coordinates of one of them, so a continuity
failure is retried with each co-crossed border as the colliding phase, and the reported
event can then be one that was not scanned. In a
peak-current converter the current reaching its reference exactly at a clock edge puts
the next phase on the other border, so both cases arise there.

Continuity is verified as the switching-manifold rank-one condition (`A_L − A_R` must be
rank one with row space the switching normal); a violation yields status
`:noncontinuous` and classification is refused (the theory is defined only for
continuous piecewise-smooth maps), while an unusable supplied normal yields `:invalid`.
Genericity (`:degenerate` on a `±1` eigenvalue),
transversality (`:nontransversal`), an absent or ambiguous colliding phase
(`:unavailable` / `:multiple_border_phases`), and invalid Jacobians (`:invalid`) each
have an explicit status and never produce a generic scenario. Companion-cycle
admissibility is left `nothing` (not decidable from the return Jacobians alone).
`BorderCollisionClassification` and `BorderCollisionPoint` are plain-data results with
full provenance (event, guard component, period, colliding phase, itinerary, `A_L`/`A_R`,
determinant invariants, spectra, `σ` counts, stability, continuity residual,
transversality, status, scenario, and a conservative inference string) and versioned
serializers. Validated against the Simpson (2014) 1D fixtures for all four scenarios,
2D border-collision-normal-form fixtures, and a period-2 cycle-phase fixture.

`border_scenario_predict(A_L, A_R; switching_normal=...)` is the explicit prediction
layer above the classifier. For a successful 2D continuous-map classification it records
the BCNF trace/determinant reduction (`tau = tr(A)`, `delta = det(A)`) and evaluates the
Banerjee-Yorke-Grebogi trapping inequality and Glendinning's transverse-homoclinic
condition. Verdicts such as `:glendinning_fixed_point_candidate` and
`:byg_trapping_candidate` are local normal-form candidates, not global robust-chaos
proofs for the original nonlinear map. For scalar data the prediction exposes only the
Farey/Stern-Brocot symbolic period-adding order (`border_period_adding_order`); the 1D
discontinuous period-adding theory is not transferred to the continuous 2D BCNF.
`border_scenario_verify` performs the targeted one-parameter sweep of the actual map.
Scalar predictions compare the observed period sequence with a predicted or supplied
prefix. BCNF robust-chaos candidates use finite-time evidence: a configured fraction of
sampled parameters must have no low-period closure and a positive largest-Lyapunov
estimate. That verification is bounded to the sampled interval, transient/iteration
budget, period ceiling, Lyapunov threshold, and initial condition.



Functions:

```julia
codim2_curve(sys, config; kwargs...)
codim2_curve(sys, config, period; kwargs...)
```

`codim2_curve` offers two engines, selected by `Codim2Config.engine`:

- `:slice_tracking` (default): for each secondary-parameter value it runs a 1D continuation branch along the primary parameter, locates the matching bifurcation points with `map_special_points`, and stitches the nearest-neighbour candidate chain into one tracked curve. Returns `Codim2CurveResult`.
- `:defining_system`: locates one point of the locus on an anchor slice, then continues the minimally augmented defining system — fixed point of the (iterated or return) map plus the eigenvector condition `(DF^N + I)v = 0` (`:pd`) or `(DF^N - I)v = 0` (`:fold`) — in the secondary parameter with pseudo-arclength continuation. Returns `Codim2ContinuationResult` whose samples follow the curve arc (including folds of the locus in either parameter), with each point solved to Newton tolerance. Supports `:pd`, `:fold`, and `:ns` (two-vector bordered system with the multiplier angle as an extra unknown). If a returned curve stops short of the requested secondary range, move `anchor_second` — a seed next to another solution sheet can stall one trace direction.

Configuration highlights:

| Field | Meaning |
| --- | --- |
| `continuation` | Primary-axis `ContinuationConfig` used for each slice |
| `second_min`, `second_max`, `second_steps` | Secondary-parameter sweep |
| `second_param_index`, `second_linked_param_indices` | Secondary-parameter injection |
| `fixed_params` | Full base parameter vector |
| `bifurcation_kind` | `:pd`, `:fold`, or `:ns` (`:hopf` accepted as an alias for `:ns`) |
| `endpoint_margin` | Reject candidates too close to the primary continuation endpoints |
| `tracking_tolerance` | Max primary-axis jump allowed when stitching neighbouring slices |
| `anchor_second`, `anchor_candidate_index` | How the stitched curve is seeded on the secondary grid |
| `diagnostics_max_points` | Sample cap for the period-doubling fallback |
| `fallback_to_stability_flips` | For `:pd`, also accept jumps of the multiplier across -1 and, on slices without any such point, other changes of stability |
| `threaded` | Opt-in multithreading: concurrent slices (slice tracking) or threaded FD-Jacobian columns + curve diagnostics (defining system); defaults to `false` |
| `engine` | `:slice_tracking` (default) or `:defining_system` |
| `curve_continuation` | Optional `ContinuationConfig` for the defining-system curve leg (its bounds/step fields apply to the **secondary** parameter); `nothing` derives settings from the secondary grid |
| `curve_diagnostics` | Record per-sample fixed-point residuals and return-map multipliers on defining-system curves (default `true`) |

Interpret the slice-tracking output in two layers:

- `raw_candidates` is the full per-slice candidate inventory;
- `primary_values` + `valid_mask` is the stitched principal curve.

For `:pd`, the slice-tracking fallback also accepts a jump of the multiplier across -1, as at a border collision. On slices with neither a period doubling nor such a jump it takes any change of stability. `candidate_sources` shows the slices on which the fallback was used. For a flow with `newton_tol` above `1e-8`, `ode_jacobian_method=:variational` locates the points more accurately. The defining-system engine instead verifies its seed against the actual multiplier gap (a flip that is really a fold/Neimark-Sacker crossing is rejected) and records per-sample multipliers so every returned point can be checked against the defining condition.

## Filippov grazing and sliding for flows

For `ContinuousODE` systems with scalar `SwitchingEvent` guards, `filippov_guard_diagnostic(sys, event_name, state, params)` evaluates the flow-side nonsmooth test functions at a state: the guard value `h(x,p)`, guard normal `∇h`, normal velocity `∇h⋅f`, and second normal derivative along the flow. Generic grazing requires `h = 0`, `∇h⋅f = 0`, and a nonzero second normal derivative; degenerate tangencies (where the second derivative also vanishes) are reported explicitly rather than promoted to a spurious grazing classification.

`filippov_grazing_points(sys, FilippovGrazingConfig(...); params, initial_point)` locates isolated grazing points along a single trajectory via dense-output refinement, returning a `FilippovGrazingResult` with a `status` (`:grazing`, `:degenerate`, `:not_found`, or `:warning`) and the located `FilippovGrazingPoint`s. `filippov_grazing_locus(sys, FilippovGrazingLocusConfig(...))` extends this to a two-parameter grazing locus by solving a signed guard-margin root on repeated secondary-parameter slices — a compact flow-grazing locus tool, not a full hybrid-segment continuation engine (the niche boundary relative to tools like COCO's `hspo` is stated explicitly, not implied).

Sliding classification is separate because it needs the two one-sided vector fields rather than a single trajectory: `filippov_sliding_segments(event, states, params, f_minus, f_plus)` classifies sampled guard-surface segments as `:attracting`, `:repelling`, `:crossing`, or `:degenerate` from the signs of the two one-sided normal velocities (`f_minus` on `h < 0`, `f_plus` on `h > 0`).

`FilippovGrazingResult`, `FilippovGrazingLocusResult`, and `FilippovSlidingResult` are plain data with versioned serializers (`serialize_filippov_grazing_result`/`deserialize_filippov_grazing_result` and the locus/sliding equivalents). See `docs/julia-package.md` for full config field references and a worked example.

## Reseeding

`ReseedConfig` controls targeted recovery when a continuation direction dies in the parameter interior. The branch tail is extrapolated, a local skeleton search is attempted, and a same-period seed resumes continuation if it makes progress.

| Field | Meaning |
| --- | --- |
| `enabled` | Master switch |
| `max_attempts` | Max reseed attempts per direction |
| `trailing_k` | Branch tail points used for extrapolation |
| `box_half_width_scale`, `box_half_width_min` | Local skeleton search box size |
| `min_progress_dp`, `min_progress_points` | Progress required to accept a resumed segment |
| `circulus_vitiosus_frac` | Avoid reseeding too close to the original seed |
| `n_skeleton_initial` | Local skeleton seed count |

The atlas enables reseeding by default. Direct continuation keeps it opt-in through the keyword.

## Periodic skeleton

Function:

```julia
find_periodic_skeleton(sys, periods, param_value; kwargs...)
```

The skeleton solver uses Newton iteration with automatic differentiation on `F^N(x, p) - x` for discrete maps and on the Poincare return map for continuous ODEs.

Use it when:

- you need seeds for continuation;
- you want a fixed-parameter inventory of periodic orbits;
- automatic continuation needs help with tighter `search_min`/`search_max` bounds.

## Automatic continuation atlas

Function:

```julia
continuation_atlas(sys, AtlasConfig(...); kwargs...)
```

Pipeline:

```mermaid
flowchart TD
    A[Reconnaissance sweep] --> B[Period/status/confidence samples]
    B --> C[Segment candidate windows]
    C --> D[Build local seed boxes from orbit clouds]
    D --> E[Find periodic skeleton seeds]
    E --> F[Run continuation]
    F --> G[Compute parameter and geometry coverage]
    G --> H{Gaps remain?}
    H -->|yes| I[Retry uncovered windows]
    I --> G
    H -->|no| J[Return atlas]
    F --> K{Branch switching enabled?}
    K -->|yes| L[Probe selected special points]
    L --> G
```

Configuration highlights:

| Field | Meaning |
| --- | --- |
| `periods` / `max_period` | Target periods |
| `brute_force` | Required reconnaissance/brute-force config |
| `continuation` | Continuation config |
| `recon_steps`, `recon_precision` | Reconnaissance grid and tolerance |
| `recon_calibration` | `:fixed` uses `recon_precision`; `:auto` calibrates the tolerance from periodic noise and aperiodic recurrence evidence |
| `recon_calibration_min_separation` | Minimum recurrence/noise separation required before an auto-calibrated threshold is accepted |
| `recon_calibration_max_periodic_anchors` | Maximum Newton-verified periodic anchors used for the noise-floor estimate |
| `recon_calibration_max_aperiodic_anchors` | Maximum extra-transient samples used for the recurrence-scale estimate |
| `recon_calibration_transient_multiplier` | Extra transient budget used when rechecking candidate aperiodic anchors |
| `recon_calibration_newton_tol` | Newton tolerance used while verifying candidate periodic anchors |
| `adaptive_recon` | Add samples near classification/confidence changes before continuation |
| `window_min_support`, `window_merge_gap` | Candidate-window segmentation |
| `seed_points_per_window`, `seed_box_padding` | Skeleton seed-box construction |
| `skeleton_retry_budget`, `continuation_retry_budget` | Recovery budgets |
| `max_refinement_depth` | Gap retry depth |
| `coverage_threshold` | Recovery threshold |
| `branch_switching` | Probe special points for connected structures |
| `reuse_neighbor_seeds` | Recycle successful skeleton seeds for nearby windows |
| `threaded` | Allow threaded substeps; a threaded run returns the same records as a serial run |
| `cache_enabled` | Allow atlas-level cache use |
| `max_recovery_attempts` | Deterministic cap on window-recovery searches |
| `time_budget_s` | Wall-clock cap; a run stopped by it is not reproducible |

Two budgets can stop the search early. `max_recovery_attempts` counts window-recovery searches, one per window whether it comes from the reconnaissance or from a gap refinement, in the atlas's own serial order, so a run it stops ends at the same point on any machine and at any thread count. `time_budget_s` stops on elapsed wall-clock time, so where it stops depends on machine speed and load. A search either budget refuses stays in the result: the window is kept with status `:unattempted` and its interval is recorded as a `:budget_exhausted` gap, so a stopped run never reads as a fully covered one. The diagnostics record `workBudgetExceeded`, `timeBudgetExceeded`, `recoveryAttempts`, and `reproducible`. Each budget flag is set only when that budget refused a search; reaching a limit with nothing left to do sets neither. `reproducible` is false only when the wall-clock budget refused a search. A robust-chaos certificate treats an atlas stopped by either budget as incomplete, so its atlas layer cannot pass. Use the attempt cap for any result that will be cited.

The atlas reports both parameter coverage and geometry-aware orbit-cloud coverage, so a branch must match the observed support rather than merely overlap the same parameter interval.

With `recon_calibration=:auto`, the initial reconnaissance pass estimates two scales and places the threshold at their geometric mean. Both are measured as *closure ratios* — `‖x₁ − x₁₊ₜ‖` on the orbit tail over `max(‖x₁‖, ‖x₁₊ₜ‖, 1)` — because that is the quantity `recon_precision` is compared against, and it is scale-free. The noise scale comes from periodic anchors whose own orbit closes to numerical precision: Newton confirms the orbit, and the anchor is admitted only when its ratio is within `recon_calibration_min_separation` of the solver/Newton tolerance floor. A nearby Newton-verified orbit is not on its own evidence that the *sampled* orbit is periodic, because a chaotic attractor contains embedded periodic orbits. The recurrence scale comes from the smallest-ratio samples that remain aperiodic after an extra-transient recheck, which is the tightest false closure chaotic recurrence achieves at the requested orbit length. If the two scales do not separate by `recon_calibration_min_separation`, the atlas records `diagnostics["reconCalibration"]["status"]` as a refusal and skips window recovery; robust-chaos certificates treat that atlas layer as inconclusive. The diagnostics carry both scales, the separation margin, the anchor counts, and a `scaleUnits` field recording that the scales are ratios.

## Phase portrait

Function:

```julia
phase_portrait(sys, PhasePortraitConfig(...); params=...)
```

Configuration:

| Field | Meaning |
| --- | --- |
| `time_start`, `time_stop` | Integration interval |
| `tail_fraction` | Fraction of the trajectory retained after transient decay |
| `poincare_crossings` | Number of crossings to keep |
| `min_crossing_time` | Time after the start during which section crossings are ignored, if the start is not on the section; limited to 1 % of `tspan_hint` |
| `max_saved_points` | Decimation cap for trajectory samples; `0` keeps all saved points |
| `maxiters` | ODE solver iteration cap |

This is an ODE-only analysis and is usually used to inspect a representative attractor before choosing a Poincare section or sweep.

## Lyapunov diagram

Function:

```julia
lyapunov_diagram(sys, LyapunovConfig(...); kwargs...)
```

Configuration:

| Field | Meaning |
| --- | --- |
| `param_min`, `param_max`, `param_steps` | Sweep interval and resolution |
| `param_index`, `linked_param_indices` | Parameter injection controls |
| `fixed_params` | Full base parameter vector |
| `transient` | Warm-up iterates / Poincare returns discarded before estimation; the separation (or tangent vector) is carried through them, so the estimate starts along the most expanding direction |
| `iterations` | Renormalized steps / returns used for the finite-time estimate |
| `perturbation` | Initial trajectory separation for the two-trajectory estimator. For flows the separation is at least `1000 × max(reltol, abstol) × max(‖x‖, 1)`, because each return is integrated separately and a separation close to the crossing error biases the exponent. With this floor the error on a strongly contracting Rössler cycle stays below `5e-5` for `reltol` from `1e-7` to `1e-11` |
| `method` | `:auto` (tangent map when the `DiscreteMap` is differentiable, else two-trajectory), `:variational`, or `:two_trajectory` |
| `neutral_tolerance` | Threshold for near-zero exponent classification |
| `divergence_cutoff` | Optional bailout for escaping trajectories |
| `min_crossing_time` | Continuous-time only: time after the start during which section crossings are ignored, if the start is not on the section; limited to 1 % of `tspan_hint` |

The result keeps one exponent per sampled parameter value plus estimator statuses and derived labels (`periodic`, `quasiperiodic_neutral_candidate`, `chaotic_candidate`, or `unresolved`).

## Lyapunov spectrum

Function:

```julia
lyapunov_spectrum(sys, LyapunovSpectrumConfig(...); kwargs...)
```

The full Lyapunov spectrum at a single operating point via the Benettin/QR
(tangent-space) method. Where `lyapunov_diagram` sweeps a parameter and reports only
the largest exponent from two diverging trajectories, `lyapunov_spectrum` evolves an
orthonormal tangent frame at one parameter set and recovers the whole ordered
spectrum. Discrete maps propagate the frame with the map's automatic-differentiation
Jacobian and reorthonormalize (QR) each iteration; continuous flows integrate the
first variational equation `dQ/dt = J(u(t)) Q` alongside the state and reorthonormalize
every `renorm_dt` of flow time. Each exponent is the time-averaged log of its QR
stretching factor. Stiff and auto-switching solvers are supported (the variational
right-hand side is element-type generic), and flow time is continuous across
reorthonormalization windows, so nonautonomous systems see the true `t`.

Configuration:

| Field | Meaning |
| --- | --- |
| `k` | Number of exponents from the top of the spectrum (`0` = full state dimension) |
| `transient` | Reorthonormalization intervals discarded so the frame aligns before accumulation |
| `steps` | Reorthonormalization intervals accumulated into the estimate |
| `renorm_dt` | Flow-only integration time between QR reorthonormalizations (ignored for maps) |
| `divergence_cutoff` | Optional bailout for escaping trajectories |

`LyapunovSpectrumResult` carries the `exponents` (largest to smallest), a `convergence`
matrix of the running finite-time estimates (one row per accumulated interval, one
column per exponent), the `estimation_status`, and `total_time` (iteration count for
maps, elapsed flow time for ODEs). Two invariants make the output easy to validate: the
exponents sum to the mean log volume-change rate — `log|det J|` for maps, and the
long-time average of the flow's divergence (the time-averaged trace of `J(u(t))` along
the trajectory) for flows — and a bounded, non-equilibrium flow always has one
numerically zero exponent along the trajectory direction. `plot_lyapunov_spectrum(result)`
shows the convergence of each exponent against the accumulation horizon.

## Basins of attraction

Function:

```julia
basins_of_attraction(sys, BasinsConfig(...); kwargs...)
```

Basins sweep initial conditions at a fixed parameter value. The output matrix stores detected periods, `0` where no period up to `max_period` was found (chaos, quasiperiodicity or a longer period), and `-1` where the orbit diverged: it passed `divergence_cutoff` or left the finite floating-point range. Integration failures of flows stay `0`, because they can come from stiffness as well as escape.

This sweep optionally runs on a GPU via `backend=` — for `sys::DiscreteMap` always, and for `sys::ContinuousODE` when the system has a GPU out-of-place RHS and `precision` is not below the section-crossing localization floor. See "Optional GPU acceleration" in `docs/julia-package.md`.

Configuration highlights:

| Field | Meaning |
| --- | --- |
| `bif_param` | Fixed parameter value |
| `max_period`, `precision` | Period detector controls |
| `iterations` | Total iterates/crossings |
| `x_min`, `x_max`, `x_steps` | First grid axis |
| `y_min`, `y_max`, `y_steps` | Second grid axis |
| `fixed_params`, `param_index` | Parameter injection |
| `min_crossing_time` | Continuous-time only: time after the start during which section crossings are ignored, if the start is not on the section; limited to 1 % of `tspan_hint` |
| `divergence_cutoff` | State amplitude beyond which a seed counts as diverged (`Inf` by default: only non-finite states do) |
| `x_index`, `y_index`, `ic_template` | Full-state initial-condition grid controls |

`BasinsResult` preserves the resolved `x_index`, `y_index`, and `ic_template`, so saved grids keep their slice-plane definition.

## Branch reachability (multistability-aware continuation)

Function:

```julia
branch_reachability(sys::DiscreteMap, branches, BranchReachabilityConfig(...); basins_crosscheck=nothing, log=nothing)
```

Bridges continuation (which knows stability) and basins (which knows reach): each continued branch is reported with the basin fraction that actually reaches it, not merely as stable/unstable. At every requested parameter knot the analysis runs a basin initial-condition census, detects each seed's terminal periodic orbit (the same discrete-map period detector `basins_of_attraction` uses), and assigns that orbit to a *stable* branch identity by period-gated, phase-invariant state-space geometry.

Key guarantees:

- **Period is never branch identity.** Two branches are compared only when their minimal period matches; among same-period branches the seed is assigned by cyclic-shift-invariant cycle distance, so coexisting same-period attractors are separated by geometry. A period group is never plurality-assigned as a block.
- **Every seed is accounted for** in exactly one of seven mutually-exclusive categories — `matched`, `unmatched`, `aperiodic`, `diverged`, `unresolved` (two same-period stable branches too close to distinguish), `stability_mismatch` (matches only an unstable branch), `outside_coverage` (its period is not represented at that knot). Category fractions use the full seed census denominator and sum to one.
- **Real branch states per knot.** The branch state at each knot is linearly interpolated between bracketing continuation points and then Newton-solved to the exact period-`T` fixed point at that knot; a branch point far from the requested sample is never substituted. A branch is `covered` only when the knot lies within its continued range (± `param_tolerance`).
- **Unstable segments are rejected** from the attracting (`matched`) fractions.

Configuration highlights:

| Field | Meaning |
| --- | --- |
| `param_samples` | Explicit parameter knots to evaluate (non-empty) |
| `param_index`, `linked_param_indices`, `base_params` | Parameter injection for the varied continuation parameter |
| `x_min`/`x_max`/`x_steps`, `y_min`/`y_max`/`y_steps` | Initial-condition census grid axes |
| `x_index`, `y_index`, `ic_template` | Full-state grid slice controls |
| `max_period`, `precision`, `iterations`, `divergence_cutoff` | Seed terminal-orbit detection (matches `BasinsConfig` semantics) |
| `param_tolerance` | Coverage slack around a branch's continued range |
| `match_tolerance`, `ambiguity_ratio` | Phase-invariant match threshold and unresolved-vs-matched arbitration |
| `stability_tol`, `newton_max_iter`, `newton_tol` | Branch stability + fixed-point solve controls |
| `branch_ids` | Optional stable branch IDs (deterministic `"branch-<k>"` fallback) |
| `threaded` | Thread the per-cell census (deterministic, thread-parity safe) |
| `ode_solver`, `ode_reltol`, `ode_abstol` | *(ContinuousODE only)* Poincaré return-map integrator key (resolved by `select_ode_solver`) and tolerances; Newton's method uses the default tolerances of `continuation_branch` where these are smaller |
| `min_crossing_time`, `ode_fd_step`, `ode_tmax` | *(ContinuousODE only)* time after the start during which section crossings are ignored, return-map finite-difference step, and integration horizon (`Inf` ⇒ `tspan_hint`-scaled) |

`BranchReachabilityResult` carries system/parameter provenance, the census grid, the global branch identities and periods, and one `BranchReachabilitySample` per knot (per-branch matched counts/fractions, the seven category counts, and per-cell `assignment` / `status` / `match_distance` / `terminal_period` matrices). Accessors: `reachability_category_counts`, `reachability_category_fractions`, `branch_reachability_fractions`, `branch_reachability_status_label`. Serialize with `serialize_branch_reachability_result` / `deserialize_branch_reachability_result` (format `"branch-reachability-v1"`).

Supplying `basins_crosscheck` (a `BasinsResult` per knot) validates the recomputed census against independent evidence after strict provenance checks (system, grid, indices, `ic_template`, `max_period`, parameter knot) plus a per-cell periodicity cross-check; it does not skip computation, and any mismatch is rejected. This cross-check requires `divergence_cutoff = Inf` because `BasinsResult` does not apply or record a cutoff.

### Continuous-time (Poincaré return-map) reachability

```julia
branch_reachability(sys::ContinuousODE, branches, BranchReachabilityConfig(...); basins_crosscheck=nothing, log=nothing)
```

For a `ContinuousODE` carrying a `PoincareSection`, the census runs on the section return map with the identical seven-category partition, stable-only branch identity, and full-census fractions as the discrete method:

- **Seeds are full-state initial conditions.** Each `(x_index, y_index)` grid cell perturbs the full-state `ic_template`; the seed is integrated without counting crossings right after the start (`min_crossing_time`), its terminal orbit detected on the section, and its q-crossing cycle reconstructed in **projected** section coordinates.
- **Branch states are projected section fixed points.** A branch's recorded `(x1, …)` are the section-projected coordinates; per knot they are interpolated from the bracketing continuation points and then Newton-corrected on the return map at the exact knot parameter. Stability is recomputed from the return-map multipliers using the projected states — the recorded `stable` flag is only a seed.
- **A full-state `template`** on the `PoincareSection` is required to lift projected fixed points back to full states for integration; its length must equal the system state dimension, and the projection indices must lie within it.
- **Honest degradation, never fabrication.** A branch whose return-map Newton solve does not converge (e.g. an integration horizon below one return time) is reported `uncovered` at that knot rather than matched against an uncorrected estimate; a seed the integrator cannot resolve to a bounded periodic orbit is `unresolved`. Neither throws nor invents a match.
- **`basins_crosscheck` is rejected for `ContinuousODE`** (throws): the return-map census cannot prove identical crossing semantics (warm-up, solver, horizon) against an independent `BasinsResult`, so parity is refused rather than faked.

The ODE integration is configured by `ode_solver` (resolved by `select_ode_solver`), `ode_reltol`/`ode_abstol`, `min_crossing_time`, `ode_fd_step`, and `ode_tmax`; the census is deterministic and thread-parity safe (`threaded=true`).

**Stiff systems (e.g. Murali–Lakshmanan–Chua):** prefer `ode_solver="auto"` (stiffness-aware) or an explicit stiff key such as `"rosenbrock23"`, tighten `ode_reltol`/`ode_abstol`, and raise the system `tspan_hint` (which scales the default `ode_tmax=Inf` horizon) so slow transients complete before section detection. The thesis validation recovers stable P1/P3/P3 MDB coexistence at `a=0.0155` with full seed accounting.

## Parameter-robustness / tolerance fields

Two clearly separated layers turn a classified 2D operating map (a `BifurcationMapResult`, optionally sharpened by per-cell status codes) into an engineering robustness deliverable. Both are pure post-processing of the map — they never rerun the model.

### A. Deterministic regime-boundary margins

```julia
regime_boundary_distances(map_result::BifurcationMapResult; cells=nothing, status_codes=nothing,
                          config=RegimeBoundaryConfig(edge_policy=:censored))
# lower-level analytic overload (physical axes + integer labels + resolved mask):
regime_boundary_distances(a_grid, b_grid, labels, resolved;
                          config=RegimeBoundaryConfig(), system_name="", param_names=(:a, :b),
                          status_evidence=false)
```

For every *known-regime* cell this reports the physical Euclidean distance to the nearest regime boundary — "how far can this operating point drift before the mode changes." Method:

- **Boundary cells** are resolved cells 4-connected to a *different* known regime or to an *unknown* cell (domain edges are handled separately by the edge policy, never as an interior boundary). Boundary cells have margin `0`.
- **`distance`** is the Euclidean distance from each cell centre to the nearest boundary *cell centre*, computed with an O(NM) generalized separable squared-Euclidean **distance transform** (Felzenszwalb–Huttenlocher lower-envelope-of-parabolas) evaluated at the **true grid coordinates**, so monotone nonuniform rectilinear grids are supported exactly with no index-distance approximation and no new dependency. This is a finite-grid convention with ≤ one cell-diagonal discretization error versus the true interface. Because the 2D norm combines raw axis coordinates, it is scientifically meaningful only when the two parameters have commensurate units/scales or have been normalized first; otherwise use the per-axis margins.
- **`distance_a` / `distance_b`** are the per-axis (single-parameter) drift margins along each grid line; `Inf` where that line carries no boundary cell.
- **Unknown cells never become a physical regime.** An unresolved cell has no margin (`distance = NaN`, `valid = false`) and forms a boundary for its known neighbours ("margin to unknown evidence").

Classification: with status evidence, `:periodic` cells are the periodic regimes and `:aperiodic_or_high_period` / `:diverged` are distinct physical regimes when `config.aperiodic_is_regime` / `config.diverged_is_regime` (default `true`); every other status is unknown. Without status evidence the semantics are explicitly reduced to periodicity-only: period `> 0` is a known regime, period `0` is unknown (aperiodic, diverged and unresolved are indistinguishable). Exactly one of `cells::MapCellGrid` or a `status_codes` matrix may be supplied, and it is validated for shape and provenance (the status periodicity must match the map's).

`RegimeBoundaryConfig.edge_policy` sets the domain-edge treatment: `:censored` (default, open) caps the reported margin at the physical distance to the sampled edge and sets `edge_censored = true` (the value is a *lower bound* — a regime change may lie just outside the window); `:boundary` treats the edge as a genuine boundary (capped, not flagged); `:ignore` leaves the raw distance (possibly `Inf`). `RegimeBoundaryResult` carries `labels`, `resolved`, `valid`, `boundary_mask`, `boundary_kind` (`0` interior / `1` regime-adjacent / `2` unknown-adjacent / `3` both), `distance`, `distance_a`, `distance_b`, `edge_censored`, `edge_policy`, `status_evidence`, `convention`, and system/parameter provenance. Accessor: `regime_boundary_summary`. Serialize with `serialize_regime_boundary_result` / `deserialize_regime_boundary_result` (format `"regime-boundary-v1"`; `Inf` and `NaN` margins are preserved distinctly).

### B. Probabilistic component-tolerance propagation

```julia
tolerance_regime_map(map_result::BifurcationMapResult, ToleranceConfig(...); cells=nothing, status_codes=nothing)
# lower-level analytic overload:
tolerance_regime_map(a_grid, b_grid, labels, resolved, config; system_name="", param_names=(:a, :b), status_evidence=false)
```

At each nominal grid cell the two parameters are independently perturbed by the stated component tolerances (`UniformTolerance(half_width)` or `GaussianTolerance(std)`; a zero scale is an exact Dirac delta) and each perturbed operating point is classified by **nearest physical-grid-cell lookup** over the same classified surrogate — integer regime labels are never interpolated. Per cell the result tracks the probability of each regime, the nominal-regime probability with its binomial standard error and **Wilson 95% score interval**, the dominant regime/probability, the categorical entropy (bits), and the **unknown** and **out-of-domain** mass, which are retained and never renormalized away (regime probabilities + unknown + OOD partition 1).

- **Exact collapse.** If both tolerances are zero the analysis returns the deterministic exact classification with no RNG/sampling error (probability `1`, CI `[1, 1]`, entropy `0`, `n_effective = 0`). If one tolerance is zero only the other axis is sampled.
- **Bitwise reproducibility.** Each cell derives an independent `Xoshiro` stream from a stable `UInt64` mix of the global `seed` and `(i, j)`, so results are bitwise identical regardless of `threaded=false`/`true` or thread count/scheduling.

This is Monte-Carlo propagation through a *finite classified-map surrogate*, not model reruns and not a closed-form tolerance proof. `ToleranceMapResult` carries the per-regime probability matrices (`Dict{Int,Matrix}`), `nominal_regime` / `nominal_resolved` / `nominal_probability`, `dominant_regime` / `dominant_probability`, `unknown_probability`, `out_of_domain_probability`, `entropy`, `nominal_standard_error`, `nominal_ci_lower` / `nominal_ci_upper`, the tolerances/seed/sample counts, and provenance. Accessor: `tolerance_regime_summary`. Serialize with `serialize_tolerance_map_result` / `deserialize_tolerance_map_result` (format `"tolerance-map-v1"`).

## Confirmed periods and circuit Monte Carlo

```julia
classify_operating_point(sys, params, OperatingPointConfig(); initial_point=nothing) -> OperatingPointResult
component_monte_carlo(build, parts, OperatingPointConfig(); n=1000, seed=1) -> ComponentMonteCarloResult
```

The period is found by a closure test: the orbit is periodic if it returns to an earlier state within the closure tolerance `precision`. A chaotic orbit can pass this test by chance when it comes close to an unstable periodic orbit. If only a few circuits in a thousand are periodic, such errors change the result noticeably. By default, `classify_operating_point` therefore checks every closure in these steps:

1. The orbit is run for `iterations` steps or section returns and tested for periods up to `max_period`.
2. Newton's method searches for the exact periodic orbit near the closure. It must converge close to its starting point, because a chaotic orbit can also close where no periodic orbit exists.
3. The multipliers of that orbit must lie inside the unit circle. The period reported is the smallest one of the exact orbit.
4. If this fails, twice the period is tried. Just after a period doubling the two halves of the orbit differ by less than the closure tolerance, and the closure test reports half the true period.
5. If that fails too, the system is run again from the initial state, by default for twice as long and with an ODE tolerance of `1e-10`, and steps 1 to 4 are repeated.

If the closure is still not confirmed, the result has `period = 0` and a positive `closure_period`; `accepted_fraction` lists such circuits as `unconfirmed`. A typical case is chaos confined to bands narrower than the closure tolerance.

With `confirmation=:rerun` the periodic orbit is not computed; the closure must instead occur again in the longer second run. `confirmation=:none` accepts the first closure.

An oscillation that dies out still crosses the section and closes like a period-one orbit. It gets the status `:steady_state` when a stable equilibrium lies within the closure tolerance of the final state or of the computed orbit. A cycle smaller than the closure tolerance therefore also counts as a steady state. With `:rerun` and `:none` the orbit is not computed, so an oscillation that is still dying out slowly can pass as period one.

An ODE whose right-hand side depends on time, such as a driven circuit, needs `confirmation=:rerun`, because its return map cannot be restarted from a section point alone.

**Limits.** A chaotic transient longer than the run is reported as aperiodic, and so is a stable orbit with a period above `max_period`. Only the attractors reached from the given initial states are found. The interval of `accepted_fraction` covers the sampling error, not classification errors.

If the right-hand side of an ODE is discontinuous, list its `switching_events`. The multipliers are then computed by finite differences, which include the effect of the jumps. If the events are not listed, that effect can be missed.

**Interval.** The Clopper-Pearson interval is exact for independent circuits. With `circuits_per_lot > 1` each lot counts as one observation, which is conservative.

### Widest acceptable tolerances

```julia
widest_tolerance(build, parts, grades, OperatingPointConfig(); accept, max_rejected=0.05, n=1000, confidence=0.95) -> WidestToleranceResult
```

`widest_tolerance` finds the widest grades with which at most the fraction `max_rejected` of the circuits is rejected. The permitted error, `1 - confidence`, is the probability of accepting a grade that exceeds this limit. Each grade is tested on new circuits, and a decision is attempted at several checkpoints. With the default settings and one group of parts they are:

| Circuits | Accepted with at most | Rejected with at least |
| --- | --- | --- |
| 90 | 0 rejected | 11 rejected |
| 180 | 2 | 17 |
| 360 | 8 | 29 |
| 720 | 22 | 51 |
| 1000 | 34 | 68 |

These limits come from one-sided Clopper-Pearson bounds, with the permitted error divided equally among the checkpoints. The exact probabilities of each decision for the default settings are:

| True rejected fraction | Accepted | Rejected | Undecided | Mean number of circuits |
| --- | --- | --- | --- | --- |
| 1% | 100% | 0% | 0% | 191 |
| 3% | 83% | 0% | 17% | 692 |
| 5% (the limit) | 2.9% | 2.8% | 94% | 967 |
| 8% | 0.1% | 94% | 5% | 500 |
| 11% | 0% | 100% | 0% | 190 |

Within one group of parts, a wider grade is tested only after the smaller ones were accepted. A wrong result therefore requires that the first unacceptable grade is accepted by mistake, so the permitted error does not have to be divided by the number of grades. With several groups the same holds along the longest list of grades, and the permitted error is divided by the number of combinations of the remaining lists.

The circuits listed as `unconfirmed` by `accepted_fraction` have an orbit that closed but was not confirmed as stable. Unless another initial state already rejects it, such a circuit counts as rejected in the test for acceptance and as accepted in the test for rejection. `doubtful` is the number of these circuits.

**Limits.** The confidence covers the sampling error only and holds for the stated distributions of the part values. Misclassified circuits are an additional source of error. If parts from one reel deviate in the same direction, describe this with `lot` and `lot_tolerance`. Tolerances between the listed grades are not tested.

### Drift with temperature and ageing

```julia
component_drift(build, parts, conditions, OperatingPointConfig(); accept, reference=first(conditions), follow=true, max_halvings=3) -> ComponentDriftResult
```

`component_drift` finds the fraction of working circuits that keep working while a condition such as the temperature changes. Each circuit accepted at the reference condition is classified at the next larger and the next smaller condition, and so on, until it is rejected or the range ends. At every condition the circuit is started from its initial states and, with `follow=true`, also from its final states at the previous condition (the carried-over states).

After the first pass the steps are halved. The new conditions are simulated for every circuit up to its first rejection, and the carried-over states are followed again through all conditions, so the failures are the same as for a grid that was fine from the beginning. Circuits rejected only from a carried-over state count as undecided, because a smaller step can keep the state in its regime. The halving ends when the change in the number of survivors plus the number of undecided circuits, divided by the number accepted at the reference, is less than half the width of the 95% Clopper-Pearson interval, when every circuit is rejected from its initial states, or after `max_halvings`. A range of conditions in which a circuit is rejected can still be missed if it is narrower than the last step.

`surviving_fraction` gives the fraction with its interval. The interval is conditional on the circuits accepted at the reference, whose own fraction is `accepted_fraction(accept, result.at_reference)`. Multiply the two fractions for the share of all circuits built that work at every condition.

### Clock jitter and current-reference noise

```julia
noise_regime(sys, params, noise, OperatingPointConfig(); initial_point, cycles=100_000, transient=1_000, seed=1) -> NoiseRegimeResult
escape_rate(sys, params, noise, OperatingPointConfig(); initial_point, factors=[1.0], cycles=1_000_000, confidence=0.95, seed=1, threaded=true) -> EscapeRateResult
acceptable_noise(result, cycles; probability=0.05) -> NamedTuple
```

A closure test cannot find a period under noise, because the orbit never returns exactly to an earlier state. `noise_regime` therefore classifies the operating point without noise first and computes its periodic orbit. It then simulates the map with noise and determines the regime from the largest Lyapunov exponent and the escapes from the orbit.

**Exponent.** The largest Lyapunov exponent measures how fast two identical circuits with slightly different states and the same noise move apart (positive) or together (negative). It is computed from the Jacobian along the noisy trajectory. Its 95% confidence interval comes from the spread of the averages over 20 consecutive segments of the run.

**Persistence of the orbit.** After every cycle, the noise-free map is iterated from the present state until it settles on the orbit. An escape is counted when it does not settle, or settles shifted by one or more cycles. An excursion that decays by itself is therefore not an escape, however large it is, and a shift by one cycle is an escape even though the state is then close to another point of the orbit. After an escape, the circuit counts as back on the orbit when these noise-free iterations lead to it and the nearest orbit point advances by one in every iteration.

| `regime` | Condition |
| --- | --- |
| `:periodic` | No escape occurs and the exponent is negative |
| `:intermittent` | At least one escape occurs, and less than half of the cycles are spent away from the orbit |
| `:chaotic` | The exponent is positive |
| `:irregular` | The exponent is negative, and there is no periodic orbit or most cycles are spent away from it |
| `:undetermined` | The confidence interval of the exponent contains zero, or the exponent could not be computed |
| `:diverged` | With noise, the state exceeded `divergence_cutoff` |
| `:invalid_state` | With noise, the state left the domain of the map, or a circuit did not return to its Poincaré section because it stopped oscillating or ran away |
| `:integration_failed`, `:steady_state`, `:insufficient_crossings` | Status of the noise-free run; nothing was simulated with noise |

The first matching regime is reported, in the order: status of the noise-free run, `:diverged` or `:invalid_state`, `:intermittent`, `:chaotic`, and then the others.

**Scatter.** `scatter` is the rms deviation from the noise-free orbit. `predicted_scatter` is the same quantity for the map linearised along that orbit and driven by the same noise. `border_margin` is the distance of an orbit point from a switching border divided by the rms variation of that distance; the smallest value over all orbit points and borders is given. It uses the `switching_events` of the system and is `Inf` when there are none.

**Escape rate.** `escape_rate` starts on the orbit, restarts there after every escape, and divides the number of escapes by the number of cycles. The limits of the rate are Garwood's exact limits for a Poisson count. Without an escape in `N` cycles the upper limit is about `3/N` at 95%. The cycles of each level are divided among 16 or more independent runs, with the same number of runs starting at each orbit point. A run ends after 100 escapes. If the noise contains a repeated sequence, the runs start at different positions of the sequence and of the orbit, and all of them are simulated to the end. The rate is then the average over the whole sequence and all its alignments with the orbit, which requires at least as many cycles as the length of the sequence times the period of the orbit. `acceptable_noise` compares the upper limit with the rate that gives the permitted probability of an escape in the requested number of cycles.

**Requirements and limits.** Both functions need `confirmation=:stability`, the default. A `DiscreteMap` must accept ForwardDiff dual numbers for the state; `noise_regime` needs them for the parameters too. Both functions describe one periodic orbit, the one reached from `initial_point`. A state that has not settled after 20,000 cycles, or after a longer time calculated from the multiplier of the orbit (`noise_free.multiplier`) when that is close to one, counts as escaped. A state that moves irregularly for a shorter time and then happens to settle on the orbit without a shift does not count as an escape. The computing time grows as the multiplier approaches one, and an orbit that needs more than a million cycles to settle is rejected with an error. Every run starts on the orbit, so it must last at least ten times as long as a deviation from the orbit takes to decay by a factor of e; otherwise an `ArgumentError` states the required `cycles`.

### Noise in circuit equations

```julia
noise_regime(sys::ContinuousODE, params, noise, OperatingPointConfig(); initial_point=nothing, cycles=10_000, transient=100, seed=1, threaded=true, solver=select_ode_solver("auto"), reltol=1e-8, abstol=1e-8) -> NoiseRegimeResult
escape_rate(sys::ContinuousODE, params, noise, OperatingPointConfig(); initial_point=nothing, factors=[1.0], cycles=100_000, confidence=0.95, seed=1, threaded=true, solver=select_ode_solver("auto"), reltol=1e-8, abstol=1e-8) -> EscapeRateResult
```

`CircuitNoise` is added to an equation of a `ContinuousODE` while it is integrated. A cycle is one return to the Poincaré section. The regimes, the escapes, the exponent and the limits of the escape rate are defined as for clock jitter above, with the noise-free return map in place of the map. States are given in the coordinates kept by the `projection` of the Poincaré section.

**Noise model.** The noise is white noise after a first-order low-pass filter with the given `bandwidth`. Its one-sided spectral density well below the bandwidth is the square of `density`, and its variance is `density^2 * π * bandwidth / 2`. The filtered noise is drawn exactly on a uniform time grid and interpolated linearly. The grid step is at most `1 / (25 * bandwidth)` and at most 1/100 of a return. A solver step is never longer than this grid step.

**Repeated crossings.** Noise that acts directly on the section variable can make the trajectory cross the section several times in quick succession. Crossings sooner than a tenth of the shortest noise-free return are ignored, so that such a group counts as one return. Noise can also push the trajectory through the section at a place where the orbit crosses in the opposite direction. With a section direction of `:up` or `:down`, a crossing therefore counts only if the circuit without noise would cross the section in that direction at the same point.

**Choice of the section.** A cycle is one return, so the escape rate depends on the section. Turns that miss the section are not counted. If the circuit leaves its orbit and returns to it during such turns, no escape is counted. When the orbit only just crosses the section, noise can remove or add a crossing, which shifts the phase and counts as an escape. Set the direction to `:up` or `:down`, and choose a section that the trajectory crosses steeply in every turn, even when noise disturbs it.

**Predicted scatter.** `predicted_scatter` is computed without a simulation. The equations are linearised along the noise-free orbit. The joint covariance of the state and the filtered noise is carried through each return and projected onto the section along the flow. The scatter follows from the covariance that repeats after one period of the orbit. The prediction holds at any bandwidth, provided that the noise is weak. As the noise grows, the prediction fails first for a coordinate that depends strongly nonlinearly on the others, such as a diode voltage.

**Requirements and limits.** The equations must not depend on time, and the system must not list switching events. The noise does not depend on the state. A run should last many times `1 / bandwidth`, because slower noise acts like a constant offset. A state counts as escaped when it has not settled within 2000 returns, or within a longer time close to a bifurcation. After an escape, `escape_rate` restarts on the orbit with new noise. The solver tolerance also limits how narrow a window can be analysed. When another orbit or a switching border is too close to be separated at the present tolerances, an `ArgumentError` asks for smaller `reltol` and `abstol`.

## 2D bifurcation map

Function:

```julia
bifurcation_map(sys, BifurcationMapConfig(...); kwargs...)
```

Core fields:

| Field | Meaning |
| --- | --- |
| `a_min`, `a_max`, `a_steps` | First parameter axis |
| `b_min`, `b_max`, `b_steps` | Second parameter axis |
| `a_index`, `b_index` | Parameter slots for the axes |
| `a_linked_param_indices`, `b_linked_param_indices` | Linked parameter slots |
| `max_period`, `precision`, `iterations` | Classification controls |
| `base_params` | Full base parameter vector |
| `divergence_cutoff` | State-amplitude bailout |
| `min_crossing_time` | Continuous-time only: time after the start during which section crossings are ignored, if the start is not on the section; limited to 1 % of `tspan_hint` |

Advanced fields:

| Field | Purpose |
| --- | --- |
| `initial_point` | Base fixed seed used at each parameter cell |
| `reuse_neighbor_seeds` | Enable path-following traversal |
| `neighbor_transient` | Reduced transient for neighbor-accelerated traversal |
| `neighbor_tile_size_a`, `neighbor_tile_size_b` | Deterministic tile sizes for neighbor traversal |
| `multistability_initial_points` | Additional fixed seeds per parameter cell, tried alongside `initial_point` |
| `lyapunov_enabled` | Estimate largest Lyapunov exponent |
| `lyapunov_iterations`, `lyapunov_transient` | Lyapunov sampling budgets; the transient (20 steps unless set) turns the separation (or tangent vector) towards the most expanding direction before the estimate starts |
| `lyapunov_perturbation` | Perturbation size for two-trajectory estimates |
| `lyapunov_method` | `:auto`, `:variational` (tangent map for maps, variational equation for flows), or `:two_trajectory` |
| `lyapunov_neutral_tolerance` | Threshold for neutral/quasiperiodic candidates |
If Lyapunov diagnostics were enabled, call `lyapunov_field(result)` to extract the co-computed `LyapunovFieldResult` without re-running the map.

This sweep optionally runs on a GPU via `backend=`: for `sys::DiscreteMap` with `reuse_neighbor_seeds=false` (the default) and no switching events / multistability / linked indices (`lyapunov_field(sys, ...)` too), and for `sys::ContinuousODE` under the same structural rules plus Lyapunov disabled, a GPU out-of-place RHS, and `precision` at or above the section-crossing localization floor. The standalone continuous Lyapunov field is GPU-eligible with the variational method when the system provides a GPU RHS and constant section normal; the explicit two-trajectory screen remains CPU-only. See "Optional GPU acceleration" in `docs/julia-package.md`.

## Adaptive bifurcation map

Automatically refines a coarse 2D map at classification boundaries using deterministic dyadic (quadtree) subdivision:

```julia
result = adaptive_bifurcation_map(sys, coarse_config, adaptive_config;
                                   initial_point=[...],
                                   backend=CPUBackend())
```

`coarse_config` is an ordinary `BifurcationMapConfig`; `adaptive_config` is an `AdaptiveMapConfig`.

**`AdaptiveMapConfig` fields:**

| Field | Default | Meaning |
| --- | --- | --- |
| `total_budget` | `1024` | Strict upper bound on unique parameter-point evaluations (coarse + refinement) |
| `max_depth` | `4` | Maximum quadtree subdivision depth (`0 ≤ max_depth ≤ 30`) |
| `refine_on_period_disagreement` | `true` | Refine when corner periods differ |
| `refine_on_status_disagreement` | `true` | Refine when corner status codes differ |
| `min_confidence` | `0.0` | Refine any cell whose minimum corner confidence is below this threshold (0 = disabled) |
| `confidence_delta` | `0.0` | Refine when max–min corner confidence spread exceeds this value (0 = disabled) |

At least one refinement trigger must be active.

`coarse_config.reuse_neighbor_seeds` must be `false`: traversal-dependent neighbor modes would make the adaptive result depend on thread scheduling and are explicitly rejected.

**Algorithm.** At max depth `D`, each coarse axis step spans `2^D` integer lattice units. Shared edge midpoints between adjacent cells have identical integer keys; deduplication is exact with no floating-point comparisons. The work queue has two phases: (A) all triggered cells are split first, (B) uniform-corner cells are centre-screened for enclosed-boundary detection. Both phases proceed in source order for deterministic output. Uniform-corner cells whose center cannot be evaluated (budget exhausted or max-depth reached) are recorded explicitly as `terminal = :uninspected` and counted in `uninspected_cell_count`. `budget_exhausted` is set only when budget blocked otherwise-eligible work; max-depth-limited cells alone do not set it.

**`AdaptiveMapResult` fields:**

| Field | Meaning |
| --- | --- |
| `samples` | `Vector{AdaptiveMapSample}` — all unique evaluated points (coarse + refinement) |
| `leaf_cells` | `Vector{AdaptiveMapLeafCell}` — final quadtree cells with bounds, sample indices, depth, terminal reason |
| `boundary_segments` | `Vector{AdaptiveMapSegment}` — conservative classification boundary edges |
| `coarse_result` | Embedded `BifurcationMapResult` from the initial uniform sweep |
| `total_budget`, `budget_used` | Requested and actual evaluation counts (`budget_used ≤ total_budget` always) |
| `coarse_evaluations`, `refinement_evaluations` | Budget breakdown |
| `budget_exhausted` | `true` iff the budget prevented at least one otherwise-eligible refinement or centre-screening step |
| `uninspected_cell_count` | Number of uniform-corner cells with unevaluated center (`terminal = :uninspected`) due to budget or max-depth limits |
| `max_depth_reached`, `max_depth_allowed` | Depth provenance |
| `flagged_cells`, `split_cells` | Refinement statistics (triggered cells, successfully split cells) |
| `compute_backend` | Backend symbol from the coarse sweep (e.g. `:cpu`) |
| `system_name`, `param_names`, `timestamp` | Provenance |

Each `AdaptiveMapLeafCell` has `terminal` ∈ `:interior` (uniform, centre confirmed), `:boundary` (classification change present or at max depth), `:budget_limited` (could not be split due to exhausted budget), `:uninspected` (uniform corners, centre not evaluated).

Boundary segments in `AdaptiveMapSegment` store physical endpoints `(a0,b0)-(a1,b1)` plus canonical neighbouring classification keys `(key_a, key_b)` and `ambiguity` ∈ `:resolved`, `:ambiguous`, `:multi_region`. Segments are derived by categorical marching-squares on each final leaf cell — no period value interpolation. For a standard two-classification two-crossing leaf, the two edge midpoints are connected directly (`:resolved`). For a checkerboard four-crossing leaf the cell centre determines the correct pairing (`:resolved`) or spokes are used if unavailable (`:ambiguous`). For three-or-more classification regimes, each crossing is connected to the cell centre as a spoke (`:multi_region`).

**Provenance summary accessor:**

```julia
s = adaptive_map_summary(result)
# => NamedTuple with system_name, param_names, coarse_a_steps, coarse_b_steps,
#    total_budget, budget_used, coarse_evaluations, refinement_evaluations,
#    budget_exhausted, uninspected_cell_count,
#    max_depth_reached, max_depth_allowed,
#    flagged_cells, split_cells, leaf_cell_count,
#    boundary_segment_count, boundary_length,
#    resolved_segments, ambiguous_segments, multi_region_segments,
#    compute_backend
```

**Serialization:**

```julia
data = serialize_adaptive_map_result(result)       # format "adaptive-map-v3"
result2 = deserialize_adaptive_map_result(data)    # exact round-trip
```

The adaptive-map serializer uses a columnar layout: `samples`, `leafCells`, and
`boundarySegments` are dictionaries of flat arrays rather than row-wise records.

## Robust-chaos region certificate

Function:

```julia
robust_chaos_region_certificate(sys, config::RobustChaosRegionConfig; kwargs...)
```

This is the plane-level counterpart of `robust_chaos_certificate`. It composes
existing primitives without changing their numerical meanings:

1. `adaptive_bifurcation_map` proposes connected candidate cells with configured
   map statuses, defaulting to `:aperiodic_or_high_period`.
2. `lyapunov_field` checks the candidate interiors on the same parameter rectangle.
3. `continuation_atlas` runs deterministic one-parameter slices through each
   region and reports stable low-period counter-evidence.
4. `basins_of_attraction` runs deterministic interior knots; undetected-period
   seeds are rechecked by a finite-time Lyapunov estimator before counting as chaotic.
5. `regime_boundary_distances` attaches the finite-grid boundary margin and
   edge-censoring flag.

`RobustChaosRegionConfig` carries the coarse/adaptive map configs, the Lyapunov
field config, atlas and basin templates, the slice axis (`:a` or `:b`), layer
thresholds, and deterministic per-region effort caps. The map and Lyapunov-field
configs must describe the same parameter rectangle and base parameters outside
the swept axes. The atlas and basin templates are filled per region/knot, so their
primary `param_index` must match the selected slice axis.

Each `RobustChaosRegion` records bounds, area, leaf-cell count, finest/coarsest
quadtree depth, layer verdicts and fractions, atlas slice counts, basin knot
counts, boundary margin, edge-censoring, named counter-evidence, and a
conservative score. `:certified` requires all layers to pass; stable atlas evidence
or failed Lyapunov/basin thresholds makes the region `:fragile`, and insufficient
coverage makes it `:inconclusive`. The claim is bounded to the adaptive scale,
field grid, atlas slice/period budget, basin knots, and boundary-distance
convention recorded in the result.

## Hardware acceptance test

`hardware_acceptance_test` composes objects that already exist rather than
recomputing anything: a measured mode sequence, the operating-map cross-section it
is compared against, a robust-chaos certificate (band- or region-level), and
optionally a regime-boundary or tolerance field supplying local margins. The result
is an accept/reject/refuse verdict with every mismatching observation named and
mapped to its certified operating point.

The verdict semantics are deliberately asymmetric. Acceptance requires an accepted
certificate verdict *and* no falsifying mismatch; a mismatch survives only when its
required parameter shift lies inside the supplied local margin plus `margin_slack`.
Missing or unresolved margin evidence yields `:inconclusive` rather than acceptance,
so a hardware claim is never granted by absence of contrary data. Axis calibration
is explicit — `:transition_affine` estimates scale and offset from matching
measured/model transition anchors and returns `:refused` when fewer than two are
available, instead of forcing an alignment.

## Cycle-to-cycle connections

`cycle_connection_seed` and `cycle_connection_continuation` extend the
connecting-orbit engine from equilibrium connections to saddle-cycle → saddle-cycle
ones. The seed search samples source-cycle phases and unstable Floquet launch
directions, integrates candidates forward, and keeps the segment approaching the
target cycle most closely; the continuation then solves the connecting mesh, both
cycle meshes, the connecting time, both periods, and two free parameters in one
projection boundary-value problem. Endpoint projections select the cycle phases and
an integral phase condition removes the connection's global time shift.

Non-hyperbolic cycles, unsupported Floquet dimensions, and degenerate orbit guesses
are rejected at the interface. Accuracy is governed by the same second-order mesh
relation as the other connection kinds (see `docs/julia-package.md`): the located
locus carries an error quadratic in the mesh spacing, so `n_mesh` must resolve the
connection's transition width and a located locus should be checked by refinement
rather than by the corrector residual alone. `:cycle_connection` results do not
populate HomCont test functions.

## Power spectrum

Function:

```julia
power_spectrum(sys, PowerSpectrumConfig(...); kwargs...)
```

Configuration:

| Field | Meaning |
| --- | --- |
| `time_start`, `time_stop` | Integration interval |
| `dt` | Uniform sampling interval for the saved signal |
| `tail_fraction` | Fraction of the saved signal retained for FFT |
| `window` | Spectral window (`:hann` or `:none`) |
| `state_index` | State coordinate analyzed |
| `maxiters` | ODE solver iteration cap |

The implementation detrends the retained tail, applies the configured window, and computes a one-sided `rfft` power spectrum. This is currently an ODE-only workflow.

## Chaos-source inverse design

Function:

```julia
design_chaos_source(sys, ChaosDesignConfig(...); initial_point, kwargs...)
```

Configuration:

| Field | Meaning |
| --- | --- |
| `operating_config` | `RobustChaosConfig` describing the desired operating band |
| `variables` | 1–3 `ChaosDesignVariable` entries (name, param index, lower/upper bounds) |
| `target` | `ChaosDesignTarget` (amplitude range, spectral flatness floor, robustness floor) |
| `signal` | `ChaosDesignSignalConfig` (state index, transient/samples for maps, `PowerSpectrumConfig` for ODEs) |
| `samples_per_axis` | Points per design-variable axis in the initial coarse grid |
| `refinement_levels` | Number of coarse-to-fine zoom levels after the initial sweep |
| `survivors_per_level` | Candidates carried into each refinement level |
| `max_evaluations` | Hard budget; never exceeded |

Each candidate is evaluated with `robust_chaos_certificate`; a representative orbit at
`operating_config.basins.bif_param` is used to compute peak-to-peak amplitude and
Wiener spectral flatness (geometric / arithmetic mean of non-DC power bins, in [0, 1]).

Design variables must not overlap the operating bifurcation parameter slot or any
linked-parameter slots. The search is fully deterministic: exact-tuple deduplication and
lexicographic tie-breaking give reproducible rankings independent of evaluation order.

A `ChaosDesignCandidate` is `feasible` only when the certificate is `:certified`,
robustness score meets the configured floor, amplitude is in the target range, spectral
flatness meets the floor, and the signal resolved without divergence. `design_chaos_source`
returns a `ChaosDesignResult` with `ranked_candidates` (feasible first, then descending
objective score), `best_candidate`, and budget/refinement statistics.

`spectral_flatness(power)` is available directly for other uses. `chaos_design_summary`
returns a plain `Dict` for display or logging. `serialize_chaos_design_result` /
`deserialize_chaos_design_result` provide versioned round-trip serialization; heavy evidence
arrays are not stored.

## Refinement

Direct branch refinement:

```julia
refined = refine_branch(sys, branch, RefinementConfig(
    from_param=0.9,
    to_param=1.1,
    ds=0.001,
    dsmax=0.005,
))
```

The workbench offers atlas preview/apply refinement with provenance-preserving history and seam-aware splicing.
For continuous ODEs, refinement uses `ode_jacobian_method` from the originating continuation configuration unless explicitly overridden.

## Status and diagnostic vocabulary

2D map classification status codes:

| Label | Meaning |
| --- | --- |
| `unknown` | No status was assigned |
| `periodic` | A finite period was detected |
| `aperiodic_or_high_period` | No period up to `max_period`; may be chaos, quasiperiodicity, or unresolved high period |
| `diverged` | State exceeded the divergence cutoff |
| `insufficient_crossings` | Continuous system did not produce enough Poincare crossings |
| `integration_failed` | ODE solver failed |
| `invalid_state` | Non-finite state was produced |

Lyapunov classification labels:

| Label | Meaning |
| --- | --- |
| `uncomputed` | Lyapunov diagnostics were not requested |
| `periodic` | Finite-period cell, Lyapunov estimate not needed for chaos classification |
| `chaotic_candidate` | Positive largest exponent above tolerance |
| `quasiperiodic_neutral_candidate` | Exponent near zero |
| `unresolved` | Estimate unavailable or not decisive |

Border-collision classification status codes (`BorderCollisionClassification.status`):

| Label | Meaning |
| --- | --- |
| `ok` | A generic scenario was issued from the determinant signs |
| `noncontinuous` | `A_L − A_R` failed the switching-manifold rank-one condition; refused (the theory applies only to continuous piecewise-smooth maps) |
| `nontransversal` | The supplied transversality measure is below tolerance |
| `degenerate` | A one-sided return Jacobian has a `±1` eigenvalue, so a determinant invariant vanishes and the signs are ambiguous |
| `multiple_border_phases` | More than one phase or guard component lies on the border; the colliding phase is ambiguous |
| `unavailable` | No phase lies on the border, or the one-sided return Jacobians could not be formed |
| `invalid` | The one-sided Jacobians are not equally sized, square, finite matrices, or the supplied switching normal is unusable |

Border-collision scenarios (`BorderCollisionClassification.scenario`): `persistence`,
`nonsmooth_fold`, `persistence_with_companion_cycle`,
`nonsmooth_fold_with_companion_cycle`, or `undetermined` (any non-`ok` status).

## Switching-map generator

Constructs a `DiscreteMap` directly from a piecewise-linear (affine state-space) circuit
description, eliminating the manual derivation step used for the hand-coded buck and boost
converters.

```julia
AffineModeSpec(A, b; duration=nothing, boundary=nothing, events=SwitchingEvent[])
SwitchingCircuitDescription(modes, period; param_names=Symbol[], name="Switching Circuit", state_dim=nothing, default_params=Float64[])
switching_map(desc::SwitchingCircuitDescription; name=nothing) -> DiscreteMap
buck_converter_description(; L=2.2e-6, T=1/0.5e6, clock_parameter=false, blanking=0.0) -> SwitchingCircuitDescription
boost_converter_description(; L=1e-3, C=12e-6, T=100e-6, clock_parameter=false) -> SwitchingCircuitDescription
cuk_converter_description(; ...) -> SwitchingCircuitDescription
sepic_converter_description(; ...) -> SwitchingCircuitDescription
```

An `AffineModeSpec` describes one operating mode: `A` and `b` are either constant `SMatrix` /
`SVector` values or parameter-dependent callables; `duration` is a callable `(x, p) -> Real` for
intermediate modes (`nothing` = final mode, consumes remaining period); `boundary` is an optional
`(x_flow, p) -> SVector` that overrides the state at the end of the mode (used to enforce exact
switching conditions such as the buck comparator trip `I = Iref`).

`SwitchingCircuitDescription` holds an ordered list of `AffineModeSpec` values and the clock period
(constant `Float64` or callable `p -> Real`). The state dimension is inferred from constant mode
matrices/vectors; pass `state_dim` explicitly for descriptions whose modes are all
parameter-dependent.

`switching_map` generates the period-advance map: each intermediate mode runs for its (clamped)
duration; the final mode consumes the remaining period. The map is ForwardDiff-compatible away from
switching borders. Switching events from all modes are forwarded to the `DiscreteMap`.

`buck_converter_description()` and `boost_converter_description()` return descriptions that reproduce
the hand-coded `buck_converter()` / `boost_converter()` to floating-point rounding for all
operating states where the switching time `tₙ ≥ 0`. (The original buck uses un-clamped negative `tₙ`
for `I > Iref`, a convention not replicated by the generator's clamped duration model.)
`cuk_converter_description()` and `sepic_converter_description()` are native fourth-order
descriptions with state order `[vC2, iL2, vC1, iL1]` and a peak-sum-current switching rule.

**Flow formula.** Each mode uses the exact affine ODE solution by exponentiating the augmented
Duhamel matrix `[[A b]; [0 0]] * τ`. This handles arbitrary state dimension, singular matrices,
defective matrices, and nilpotent chains through one ForwardDiff-compatible scaling-and-squaring
matrix-exponential path.
