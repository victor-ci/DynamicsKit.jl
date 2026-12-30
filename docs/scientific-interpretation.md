# Scientific interpretation guide

> The [documentation site](https://victor-ci.github.io/DynamicsKit.jl/dev/) is replacing this guide. Where the two
> differ, the reference on the site is correct.

This guide explains how to read DynamicsKit outputs without over-interpreting them.

## Brute-force sweeps vs continuation branches

| Feature | Brute-force sweep | Continuation branch |
| --- | --- | --- |
| Object traced | Attractor reached by simulation | Periodic solution of the map/Poincare map |
| Stability | Usually stable attractors only | Stable and unstable branches can appear |
| Initial condition dependence | Strong | Seed dependence mainly affects which branch is started |
| Good for | Observed behavior and bifurcation diagrams | Branch geometry, folds, bifurcations, unstable structure |
| Can miss | Coexisting attractors, unstable or tiny windows | Attractors not connected to chosen seeds or failed solves |

Use both when possible. Agreement between a brute-force cloud and stable continuation points is strong evidence. Disagreement is also meaningful: it can indicate unstable branches, multistability, insufficient transient, missed windows, or solver issues.

## Period detection and period `0`

Period detection compares the base post-transient point with later points and selects the smallest return whose closure error is below a tolerance-scaled threshold.

The public heatmap-like result matrices use:

- positive integers for detected periods;
- `0` for "no finite period was detected."

`0` is intentionally backward-compatible and broad. Diagnostics distinguish:

| Status | Interpretation |
| --- | --- |
| `aperiodic_or_high_period` | Could be chaos, quasiperiodicity, unresolved high period, or a transient that did not settle |
| `diverged` | State amplitude exceeded a cutoff |
| `insufficient_crossings` | ODE did not cross the Poincare section enough times |
| `integration_failed` | ODE solver failed |
| `invalid_state` | Non-finite state was produced |

Closure confidence is a numerical clue, not a proof. Low confidence around a detected period means the return was close enough to pass the threshold but may deserve finer sampling, a longer transient, or an independent check.

## Fixed-seed vs neighbor-seeded 2D maps

Fixed-seed maps answer:

> Starting every parameter cell from the same initial condition, what finite period is detected?

Neighbor-seeded maps answer a different question:

> If I traverse parameter space and use the previous cell's final state as the next cell's seed, what branch/path do I follow?

| Mode | Meaning |
| --- | --- |
| Fixed initial condition | Reproducible pointwise classification map. |
| Neighbor continuation, full transient | Hysteresis/path-following scan using neighbor final states while keeping the full transient. |
| Neighbor continuation, accelerated transient | Same path-following scan with reduced transient after the first cell/tile. |

Neighbor modes are scientifically meaningful for branch following and hysteresis, but they are traversal-dependent. A mismatch with fixed-seed output is not automatically an error.

## Multistability

Single-seed sweeps can hide coexisting attractors. A cell can look period-1 from one seed and chaotic or period-3 from another.

The multistability map mode samples extra initial conditions per parameter cell and reports:

- dominant period;
- set of periods observed;
- coexistence flags;
- attractor counts;
- basin-fraction entropy;
- selected seed summaries.

Use this mode for systems known to have coexisting attractors, especially the memristive diode bridge and parameter windows near basin boundaries.

### Branch reachability

The multistability map answers "what coexists at this parameter cell"; `branch_reachability` answers the complementary question "which *continued branch* does each initial condition actually land on, and with what basin fraction." It pairs continuation branches with a basin census and assigns every seed's terminal periodic orbit to a stable branch identity by period-gated, phase-invariant cycle geometry.

Interpretation cautions:

- **Period is not identity.** When several stable attractors share a period, the basin fraction reported for a branch reflects geometric assignment of each seed's terminal cycle, not a plurality vote over the period group. Two same-period branches can split a basin (e.g. the analytic bistable cubic map splits exactly 50/50), and the fractions distinguish them.
- **Read the category census, not just the matched fractions.** The seven categories (`matched`, `unmatched`, `aperiodic`, `diverged`, `unresolved`, `stability_mismatch`, `outside_coverage`) partition the full seed census. A large `unmatched` or `outside_coverage` fraction means the continuation set is incomplete for that parameter (an attractor is reached that no supplied branch represents), not that reachability failed. `stability_mismatch` and `unresolved` flag seeds that only geometry-match an unstable branch or cannot be told apart between two same-period branches.
- **Coverage matters.** A branch is only scored where its continuation actually reaches the knot; outside its range it is `covered = false` and contributes no matched fraction. Fractions are always relative to the full seed grid, so they are comparable across knots and branches.
- **Continuous-time seeds are full states; branches are projected.** For a `ContinuousODE` the census runs on the Poincaré return map: seeds are full-state initial conditions, but branch fixed points and the seed's terminal cycle are compared in *projected* section coordinates (the section must carry a full-state `template` to lift them back for integration). Branches are Newton-corrected on the return map and their stability recomputed from the return-map multipliers, so the recorded continuation `stable` flag is only a seed. A branch whose return-map solve does not converge is honestly `uncovered`, and a seed the integrator cannot resolve to a bounded periodic orbit is `unresolved` — the return map degrades rather than fabricating matches. `basins_crosscheck` is rejected for `ContinuousODE`, since a return-map census and an independent basins census need not share crossing semantics (warm-up, solver, horizon).

### Parameter-robustness / tolerance fields

`regime_boundary_distances` and `tolerance_regime_map` turn a classified operating map into a statement about tolerance robustness. Both only post-process the map and never rerun the model, so their results are no more accurate than the map itself.

- **Margins are to a boundary *cell centre*, not the true interface.** `regime_boundary_distances` reports the Euclidean distance to the nearest boundary cell centre on the sampled grid. This is a finite-grid convention carrying ≤ one cell-diagonal discretization error versus the continuous interface; refine the map to tighten it. The 2D norm combines raw parameter coordinates and is not physically meaningful for heterogeneous units or strongly different scales unless the axes are normalized first. Per-axis `distance_a` / `distance_b` are the single-parameter drift margins in each parameter's own units and are `Inf` when that grid line carries no boundary.
- **Unknown is not a regime.** Cells whose regime cannot be resolved (period `0` without status evidence, or non-informative status codes) are treated as unknown: they get no margin and form a boundary for their neighbours. A margin therefore answers "distance to a *different known regime or to the edge of knowledge*," conservatively. Read `status_evidence`: without status codes the classification is periodicity-only and cannot separate chaos, divergence, and solver failure.
- **The edge policy changes the meaning.** Under the default `:censored` policy a margin capped by the sampled-domain edge is flagged `edge_censored` and must be read as a *lower bound* — a regime change may lie just outside the window. Do not report a censored margin as the true distance.
- **Tolerance probabilities are surrogate propagation, not a proof.** `tolerance_regime_map` estimates, by nearest-cell Monte-Carlo lookup over the fixed classified map, the probability that a tolerance-perturbed operating point stays in each regime. It is neither model reruns nor a closed-form tolerance bound; its resolution is the map's resolution, and integer regime labels are never interpolated. Report the Wilson interval, not just the point probability.
- **Do not renormalize away unknown / out-of-domain mass.** Probability that lands in unknown cells or leaves the sampled domain is kept as its own category; the regime probabilities plus unknown plus out-of-domain sum to one. Rescaling the regimes to sum to one would fabricate confidence the map does not have. When both tolerances are zero the map collapses exactly to the deterministic classification (probability 1, entropy 0), which is the intended consistency check.

### Part tolerances, drift and noise

`component_monte_carlo`, `widest_tolerance`, `component_drift`, `noise_regime` and `escape_rate` simulate each circuit directly, so their results do not depend on the resolution of a bifurcation map. The results apply only to the model, part values, drift laws and noise levels you supply.

#### Circuit Monte Carlo

`accepted_fraction` gives the fraction of circuits that satisfy your `accept` rule, with a confidence interval. These are called working circuits below. The interval covers the sampling error only. Errors from wrong part distributions, parts left out of the model or the model itself are additional.

| What you see | What it means | What to do |
| --- | --- | --- |
| Many `unconfirmed` circuits | Their orbit nearly closes, but no stable periodic orbit was found. In a measurement they can look periodic. | Report their number if it could change the conclusion. |
| Only a few periodic circuits | More circuits may be periodic, because a long chaotic transient can hide a stable periodic orbit. | Repeat the run with more `iterations` before relying on the fraction. |

#### Widest acceptable tolerances

`widest_tolerance` tests whether a tolerance grade, such as ±5%, is acceptable, which means that at most the fraction `max_rejected` of the circuits is rejected. Each test stops as soon as the decision is clear. This early stop biases the fraction seen in the test, so run `component_monte_carlo` with a fixed `n` when you need the fraction itself.

A grade is marked `:undecided` when the tested circuits do not show whether the rejected fraction is above or below `max_rejected`. The search treats it as not accepted. If the grade matters, look at `doubtful`, the number of circuits whose acceptance depends on an unconfirmed orbit. When it is small, repeat the search with a larger `n`. When it is large, more circuits may not settle the decision.

#### Drift with temperature and ageing

`surviving_fraction` gives the fraction of the circuits working at the `reference` condition that also work at every other condition tested, for example at every temperature. At each condition a circuit is started from its initial states, as if it were switched on there. With `follow=true` it is also started from the states it reached at the previous condition, as if it had stayed on.

The result depends on the drift and ageing laws written in `build`. Datasheets give few typical values for these laws. Most of the values they state are limits, so a calculation based on them describes the worst case. Vary each assumed value to see whether the conclusion depends on it.

| What you see | What it means | What to do |
| --- | --- | --- |
| The number of surviving circuits in `refinement` still changes at the last halving | The steps may be too large. A failure in a narrow range between two conditions is then missed, which makes the surviving fraction too high. A large step can also push a circuit that stayed on into another regime, which makes the fraction too low. | Use a finer grid of conditions or a larger `max_halvings`. |
| The starts of one circuit give different results | The circuit has coexisting regimes, the run is shorter than its chaotic transient, or the step from the previous condition is too large. | Repeat the circuit with more `iterations` and with smaller steps to tell these apart. |
| `from_initial` and `from_previous` are both `true` in `first_failures` | The circuit was rejected from at least one initial state and from at least one state it reached at the previous condition. The individual starts can still have ended in different regimes. | Compare the entries of the circuit in `outcomes`. |

#### Clock jitter and current-reference noise

Noise can drive a circuit so far from its periodic orbit that it does not return by itself, or shift it along the orbit by one or more cycles. Either event is called an escape. The average time between escapes falls steeply as the noise grows. In the period-3 window of the boost converter at 4.87 A, it falls from about 200,000 cycles at 0.4% clock jitter to about 1,000 cycles at 0.6%. State an acceptable noise level together with the number of cycles and the permitted probability of an escape.

| What you see | What it means | What to do |
| --- | --- | --- |
| `:periodic` | No escape occurred in the simulated cycles, but rarer escapes can be missed. The default of 100,000 cycles is only one second of operation at a 100 kHz clock. | Use `escape_rate` to find how often escapes occur over longer times. |
| `:periodic` with a large `scatter` | The circuit stays on its orbit, but its rms deviation from the noise-free orbit (`scatter`) is large. | Compare `scatter` with the permitted deviation of the voltage or current. |
| `scatter` differs clearly from `predicted_scatter` | The deviations are too large for the linear approximation behind `predicted_scatter`. This happens when the orbit passes close to a switching border (`border_margin`, the distance to the border divided by its rms variation, is below about 4) or when the operating point is close to a bifurcation, where deviations decay slowly and add up. | Use `scatter`, which is computed in the full simulation. |

The other regimes are defined in [Analysis methods](analysis-methods.md#clock-jitter-and-current-reference-noise).

#### Noise in circuit equations

A periodic window can be too narrow to be observed in a real circuit, because the noise of the circuit drives the state out of the periodic orbit. `escape_rate` shows how strong the noise must be for this to happen. In the Vilnius oscillator with the part values of `docs/examples/circuit_noise.jl`, the narrow period-6 window at `a = 0.361854` is lost at a much lower noise level than the wide period-4 window at `a = 0.373`. At 30 times the noise of a typical amplifier, the circuit leaves the period-6 orbit after 100 to 200 returns on average. On the period-4 orbit it stays for more than 200 returns on average, even at 1000 times the amplifier noise.

Compare the level at which a window is lost with all the noise that reaches the circuit. Supply ripple and interference are often stronger than the noise of the parts. They are not random, so `CircuitNoise` describes them only roughly.

Read the regimes as in the table for clock jitter above. Here a cycle is one return to the section and the default is 10,000 cycles. The remarks on switching borders do not apply.

## Lyapunov diagnostics

Largest-Lyapunov estimates help split period `0` cells into candidates:

| Exponent behavior | Label |
| --- | --- |
| Positive above tolerance | `chaotic_candidate` |
| Near zero | `quasiperiodic_neutral_candidate` |
| Negative or estimate unavailable but no period found | `unresolved` |

These are estimates. Treat them as diagnostics to guide further analysis, not as final proofs. Increase iterations, compare neighboring cells, and inspect phase portraits or return maps for publication-level claims.

The same estimator is also available as a standalone 1D `lyapunov_diagram` sweep. Use that when you want a route-to-chaos summary along one parameter without running a full 2D map. For direct 2D exponent sweeps, `lyapunov_field(sys, config)` computes the field without first paying for a period map. For combined 2D maps with `lyapunov_enabled=true`, `lyapunov_field(result)` still exposes the co-computed field as a first-class result so plotting the exponent layer is a presentation choice, not a separate computation.

## Power spectra

Power spectra answer a different question from Lyapunov estimates:

| Spectrum shape | Typical interpretation |
| --- | --- |
| One or a few sharp lines | Periodic or frequency-locked regime |
| Many incommensurate sharp lines | Quasiperiodic / torus-like candidate |
| Broadband floor or smeared peaks | Chaotic or strongly modulated regime candidate |

Use spectra together with phase portraits and Lyapunov diagnostics. A broadband spectrum alone is not a proof of chaos, and a near-zero Lyapunov exponent alone is not a proof of quasiperiodicity.

## Multipliers, Floquet spectra, and stability

For a period-N map orbit, multipliers are eigenvalues of the derivative of `F^N` at the orbit. For ODEs, Floquet/Poincare multipliers describe the linearized return to the section.

Rules of thumb:

| Diagnostic | Interpretation |
| --- | --- |
| All multiplier moduli below 1 | Locally attracting periodic orbit |
| One multiplier crosses `-1` | Period-doubling candidate |
| One real multiplier crosses `+1` | Fold/limit-point or branch-point candidate |
| Complex pair crosses unit circle | Neimark-Sacker/torus candidate for maps/Poincare maps |
| Large residual norm | Branch point may not solve the periodicity equation accurately |

Always consider residuals and solver warnings together with multiplier spectra.

## Codimension-2 curves

`codim2_curve` turns those 1D bifurcation clues into a traced locus across a second parameter. Read it with the same caution as any stitched diagnostic:

| Field | Interpretation |
| --- | --- |
| `raw_candidates` | Every candidate bifurcation location found on each secondary slice |
| `primary_values` + `valid_mask` | The one stitched curve chosen by nearest-neighbour tracking |
| `candidate_sources` | Whether a slice came from explicit special points or the PD stability-flip fallback |
| `slice_statuses` / `slice_messages` | Whether continuation succeeded and whether a candidate was actually found |

If a scientifically important segment only appears through the `:stability_flip` fallback, validate it against the multiplier spectra and, when possible, a nearby Lyapunov field or brute-force map. The stitched curve is meant to summarize a branch family, not to replace the underlying slice evidence.

A stability flip is not automatically a period doubling: a multiplier can leave
the unit circle through +1 (fold), −1 (flip), or as a complex pair
(Neimark–Sacker), and the flip fallback cannot distinguish them. The
`:defining_system` engine resolves this ambiguity — it verifies the seed
candidate against the actual multiplier gap to the requested defining value and
records per-sample multipliers on the returned `Codim2ContinuationResult`, so
every point of the locus carries its own evidence that the defining condition
holds. Defining-system curves are solved to Newton tolerance and may fold back
in either parameter; a fold of the locus itself
(`curve_fold_secondary_values`) is an organising-point candidate worth
inspecting rather than an artifact. Such a turning point is coordinate-dependent
and is not by itself a cusp: a cusp is the intrinsic fold degeneracy where the
fold normal-form coefficient `b = 1/2<p,B(q,q)>` vanishes, which
`codim2_special_points(...; detect=[:cusp])` locates by evaluating `b` along the
locus rather than by locus turning.

## Special points

Continuation can record special points such as folds, period doublings, branch points, and Hopf/Neimark-Sacker-like markers depending on system type and BifurcationKit detection level.

The atlas can optionally use special points for limited branch switching. This is budgeted and local: it is meant to discover nearby connected structures without turning the atlas into an exhaustive global continuation engine.

## Continuous-time systems and Poincare sections

ODE analyses reduce continuous trajectories to a Poincare map by recording section crossings.

Important section choices:

- condition function and crossing direction;
- projected state coordinates retained as map coordinates;
- full-state template used to lift projected coordinates back into the ODE state;
- minimum crossing time to avoid counting the initial point as an immediate crossing.

If a continuous analysis returns sparse data or many period `0` cells, inspect crossing diagnostics before interpreting it as dynamics. The trajectory may simply not be hitting the section within the requested time/budget.

## Variational vs finite-difference ODE derivatives

ODE continuation can estimate Poincare-map derivatives by finite differences or, when requested, by variational-equation monodromy.

| Method | Strength | Cost/risk |
| --- | --- | --- |
| Finite difference | Robust fallback, simple assumptions | Many integrations per Jacobian and lower accuracy near stiff regions |
| Variational | Better accuracy and speed for smooth systems | Assumes smooth differentiability across the integrated segment |

For nonsmooth or switching systems, derivative-based smooth bifurcation labels can be incomplete. Use switching-event diagnostics and physical guard interpretation.

## Nonsmooth and switching systems

Power-electronics maps and switching circuits can have border collisions, saturation events, duty clamps, and grazing-like behavior. These may not look like smooth folds or period doublings.

`SwitchingEvent` metadata reports proximity to guard surfaces. A branch or map cell near a guard deserves interpretation as a nonsmooth event candidate even if the smooth multiplier story appears ordinary.

When a fixed point or period-`q` cycle of a **continuous** piecewise-smooth map crosses a switching manifold, `border_collision_classify` / `border_collision_at_cycle` / `border_collision_points` classify the border collision from the two one-sided ordered `q`-return Jacobians `A_L`/`A_R`. The verdicts follow the Feigin/Simpson/di Bernardo determinant signs: `sign(det(I-A_L)·det(I-A_R))` distinguishes the cycle **persisting** across the border from a **nonsmooth fold** (the cycle existing on one side only), and `sign(det(I+A_L)·det(I+A_R))` reports whether a **companion `2q`-cycle** is created. These are exactly the four generic scenarios; they are reported explicitly rather than collapsed into a single label.

Read these results conservatively. The classification is valid only for *continuous* maps: a map that fails the switching-manifold rank-one continuity condition is reported as `:noncontinuous` and left unclassified rather than forced into a scenario. A `±1` return-multiplier (`:degenerate`), a non-transverse crossing (`:nontransversal`), or an ambiguous colliding phase (`:multiple_border_phases`) likewise yield explicit non-generic statuses. **The determinant-sign scenario is not a chaos verdict.** Border collisions of nonsmooth maps *can* produce transitions with no smooth analogue (a direct route to chaos, period-adding, robust chaos), but those are not inferred here from spectral radii; stability is reported separately, and a robust-chaos claim needs the dedicated robust-chaos certificate plus its evidence layers. Treat the `σ₊`/`σ₋` counts as tolerance-aware diagnostics and defer to the determinant signs when `sigma_reliable` is false.

## Practical validation checklist

Before treating a result as scientifically meaningful:

1. Compare brute-force attractor samples with stable continuation branches.
2. Check residuals and multiplier spectra on continuation branches.
3. Inspect period `0` status counts rather than only the period matrix.
4. Use Lyapunov estimates for suspected chaos/quasiperiodicity.
5. Run multiseed maps or basins where coexistence is plausible.
6. For ODEs, inspect crossing diagnostics and phase portraits.
7. For switching systems, inspect guard-distance diagnostics.
8. Rerun important claims with finer steps, more iterations, or independent initial conditions.
