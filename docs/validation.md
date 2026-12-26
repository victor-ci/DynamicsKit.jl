# Validation and quality gates

Validation in DynamicsKit has two layers:

- software correctness: tests, serialization, cache invariants, and package-quality (Aqua) checks;
- scientific reliability: diagnostics, cross-method comparisons, convergence checks, and benchmark reproducibility.

## Julia quality gates

Full suite:

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

Focused targets:

```sh
julia --project=. -e 'using Pkg; Pkg.test(test_args=["quality"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["systems"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["brute-force"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["lyapunov"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["codim2"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["spectrum"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["continuation"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["skeleton"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["atlas"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["basins-map-refine"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["branch-reachability"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["tolerance-fields"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["component-tolerance"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["widest-tolerance"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["component-drift"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["cycle-noise"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["circuit-noise"])'
julia --project=. -e 'using Pkg; Pkg.test(test_args=["public-api"])'
```

Contract/boundary targets: `parameter-mapping`, `accessors-contract`, `kernels-contract`, `cache-hook`.

Threaded sweep/atlas validation:

```sh
JULIA_NUM_THREADS=4 julia --project=. -e 'using Pkg; Pkg.test()'
```

The full suite includes package-quality checks through Aqua.jl, and runs in CI on every push to
`main` and every pull request (see `.github/workflows/CI.yml`).

### GPU validation scope

All GPU kernels have vendor-neutral CPU-seam coverage, and CUDA/AMDGPU tests remain device-gated when
their runtimes or hardware are absent. The CUDA path has additionally been validated on a physical
NVIDIA RTX 4090 using CUDA.jl 6.2.1 and Julia 1.11.9. The hardware run verified `:cuda` backend
provenance and exact CPU/CUDA periodicity parity for multi-resolution discrete Hénon
`bifurcation_map` sweeps, discrete basins, standalone discrete Lyapunov fields, continuous Rössler map
and basin sweeps, and memristive-diode-bridge P1/P3 parameter maps and coexistence basins. The expanded
benchmark requires exponent/status/sample parity for `lyapunov_field` and exact periodicity parity for
the other paths. AMDGPU still has no physical-device result and remains hardware-unvalidated. See
`docs/benchmarks.md` for the reproducible CUDA benchmark, measured performance boundaries, and output
fields.

## Validation scripts

`docs/validation/` holds executable scripts that check specific, named claims against a closed-form
analytic result, an independent reference implementation already shipped in this repository, or a
cited external literature source, each reporting a pass/fail verdict per claim. See
`docs/validation/README.md` for the full script list and the shared conventions (gate format, required vs.
informational, when internals vs. public API are used). Run one with:

```sh
julia --project=. docs/validation/switching_maps.jl
```

## Scientific validation matrix

| Feature | Validation approach |
| --- | --- |
| Hidden-period atlas probes | Confirm separated same-period candidates can both be recovered |
| 2D map status outcomes | Exercise periodic, aperiodic/high-period, diverged, insufficient-crossing, integration-failure, and invalid-state cases |
| Closure confidence | Include near-recurrence samples that should remain low confidence |
| Branch multipliers | Compare stored diagnostics with recomputed spectra and ensure serialization round-trips |
| Residual norms | Verify period-map residuals remain below chosen thresholds for accepted branches |
| Minimal-period trimming | Confirm period-N continuation drops lower-period aliases when requested |
| Folded branch ordering | Confirm refinement preserves continuation ordering through non-monotone parameter folds |
| Atlas coverage | Compare parameter coverage and geometry/cloud coverage |
| Branch switching | Verify requested/applied diagnostics and budget limits |
| Neighbor seed reuse | Verify cache hit/miss diagnostics and no cross-regime contamination |
| Variational ODE derivatives | Compare against finite-difference fallback on smooth ODE cases |
| Switching events | Confirm guard-distance summaries near converter borders/clamps |
| Switching-map generator | `docs/validation/switching_maps.jl`: n-dimensional affine-flow exactness against `Base.exp` at three sizes/structures; the generator reproduces the independently hand-coded buck/boost maps exactly; the Cuk and SEPIC converters' first period-doubling point located via public continuation against their literature sources (Debbat, El Aroudi, Bouyadjra 2012; Debbat, El Aroudi, Giral, Martinez-Salamero 2002). The Cuk threshold is pinned three ways: the flip lands at duty `D = 1/2` as current-programmed control requires, the located reference current agrees with the lossless steady-state peak `Vin·D/((1−D)²R)` to the inductor-resistance loss the closed form omits, and the source's approximate 4.0 A is recovered at `Vin = 20 V` |
| Multistability maps | Confirm coexistence flags and basin fractions on multiseed examples |
| Branch reachability | Analytic bistable cubic map `x' = 1.5x - 0.5x^3, y' = 0.5y` (stable `(±1,0)`, unstable origin, `x=0` boundary): a symmetric even grid avoiding `x=0` splits exactly 50/50 across the two same-period P1 branches, proving same-period identity matching; plus unstable-branch zero reachability, unmatched tolerance, aperiodic/diverged accounting, category fractions summing to one, phase-invariant period-2 matching, multi-knot coverage, thread parity, evidence-crosscheck provenance rejection, config validation, and serialization round-trip. Continuous-time (Poincaré return map) reachability is covered by an analytic planar bistable radial flow `dr/dt = -(r-1)(r-2)(r-3)`, angular speed 1 (stable P1 cycles `r=1`/`r=3`, unstable separator `r=2`) on an upward `y=0` section projecting `x`: a tiny 8-seed grid straddling `r=2` splits exactly 4/4 (fractions 0.5/0.5) with both branches Newton-corrected to stable, the unstable `r=2` branch attracting zero, category partition, phase invariance across section phases, thread parity, an honest solver-horizon failure (seeds `unresolved`, branches `uncovered`, no throw/fabrication), and `basins_crosscheck`/section/config validation. Thesis validation additionally recovers MDB P1/P3/P3 coexistence at `a=0.0155` with fractions 20/28, 4/28, 4/28 and longer-transient period stability. |
| Tolerance fields | Deterministic regime-boundary margins checked against closed-form geometry: vertical and diagonal linear boundaries on uniform grids, circular-boundary discretization error ≤ one cell diagonal, genuinely nonuniform grids matched cell-for-cell against brute-force nearest boundary-cell centres, per-axis `Inf` on boundary-free lines, conservative unknown masks, and all three edge policies with censor flags. Probabilistic tolerance propagation: exact zero-tolerance collapse, one-axis-zero distributions, a Gaussian linear-boundary probability recovered against the closed-form normal CDF within Monte-Carlo error, out-of-domain mass retained (regimes + unknown + OOD partition one), Wilson intervals, status-code vs periodicity-only semantics, bitwise deterministic reruns and thread parity, config/input validation, serialization round-trip, and a moderate-grid performance measurement (`tolerance-fields` target). Thesis validation additionally grounds the margins and seeded tolerance response on the full citable D2 buck map near the recorded `R≈3.335 Ω` transition. |
| Circuit Monte Carlo | Logistic map with known periods, including both sides of a period doubling and closures where no periodic orbit exists; radial oscillator with a closed-form multiplier; part distributions and lot correlation against exact values; boost converter in its chaotic band; Vilnius circuits with stored periods (`component-tolerance` target) |
| Widest tolerance | Exact probabilities of a wrong decision at the limit for several limits and numbers of circuits; a circuit that fails in a narrow band of deviations, where a wide grade passes and a smaller one fails; two groups of parts; repeatability of every test; unconfirmed orbits (`widest-tolerance` target) |
| Component drift | Linear drift with the exact distribution of the first failure; windows found only after halving the steps; halved steps against a grid that was fine from the beginning; a bistable map in which the starts end in different states; radial oscillator with a closed-form multiplier; boost converter with an ageing capacitor (`component-drift` target) |
| Cycle noise | Scatter of a linear map against its exact variance for independent, edge and sequence noise, with multipliers up to ±0.95; skew tent map with a varying peak against its exact exponent; escape rates against known probabilities, including an escape by a shift of one cycle, a period-2 orbit whose basin boundary lies away from the midpoint, and a coexisting orbit very close by; repeated sequences in every position relative to the orbit; distance from a border with a known variance; boost converter in its period-3 window and on its period-4 orbit; generated buck converter with blanking (`cycle-noise` target) |
| Circuit noise | Rms value, correlation and density of the filtered noise; scatter of a circular orbit against its exact variance for bandwidths from far below to far above the oscillation frequency; tangent vector under strong noise against finite differences; Rössler period-2 cycle against a separate fixed-step integration; escape rate of a bistable oscillator against the numerical solution of its diffusion equation, including noise strong enough to cross the section repeatedly; slowly settling orbits; orbits with short and long returns; a tilted section; Vilnius oscillator in a period-4 window; a system without dual-number support (`circuit-noise` target) |
| Lyapunov maps | Confirm positive/neutral/unresolved classifications on known regions |
| Lyapunov spectrum | Benettin/QR spectra recover analytic maps/ODEs, the Hénon volume invariant, and the Rössler `(+, 0, −)` signature |
| Transverse-exponent field | Analytic radial-phase oscillator with a known closed-form transverse exponent; Vilnius variational field checked on the CPU seam and against cache-hook semantics. `docs/validation/transverse_exponent_field.jl` additionally runs a self-computed Vilnius operating-map grid and confirms the variational field's spurious-positive rate on interior periodic cells is no worse than (and typically far below) the legacy two-trajectory estimator's, while both fields agree on most chaotic cells. |
| Robust-chaos region certification | Integration tests on an analytic cat-map fixture (single-region and two-parameter-region certification), source-result reuse across the Lyapunov/atlas layers (including malformed/mismatched-input rejection), and serializer round-trips (including empty/nonempty stable-evidence payloads). `docs/validation/robust_chaos_region_certification.jl` additionally confirms, on an analytic striped-cat-map fixture (certified-region coverage, periodic-strip exclusion, budget monotonicity, deterministic replay, coverage-field round-trip, edge censoring) and physical buck-converter grounding (C = 2 µF yields a certified region crossing the recorded Iref = 2 A robust band; C = 0.1 µF does not certify the recorded window cluster), that all required gates pass. |
| Collocation orbit continuation | Analytic radial-oscillator period/amplitude/multiplier; agreement with return-map shooting on the Vilnius and stiff MDB period-1 branches |
| Connecting-orbit continuation (homoclinic/heteroclinic/cycle-to-cycle) | `docs/validation/cycle_to_cycle_connections.jl`: an analytic rotating-Nagumo fixture recovers the closed-form two-parameter locus and both cycle-phase endpoints; automatic seed discovery reaches the same connection without an explicit orbit guess; a purely attracting cycle and a degenerate (constant/repeated-point) orbit guess are both refused at the API boundary |
| Map special points | Analytic Hénon period-1 flip (a=0.3675) and fold (a=−0.1225); boost-converter subharmonic period-doubling recovered where BifurcationKit emits none |
| Border-collision classification and scenario prediction | Simpson (2014) 1D fixtures for all four scenarios — persistence `(0.4, -0.4)`, nonsmooth fold `(2, -0.4)`, persistence-with-companion `(0.4, -1.5)`, fold-with-companion `(2, -1.5)`; 2D border-collision-normal-form fixtures with rank-one continuity; discontinuity, unusable switching normals, `±1` degeneracy, nontransversality, and marginal-stability rejections; scale/overflow checks for eigenvalue-based genericity and LU-derived determinant signs; branch-crossing location with known answer (`μ*=0`); a true period-2 cycle-phase fixture proving `q`-return handling; serialization round-trips. Scenario prediction adds Farey/Stern-Brocot scalar period-adding order, BYG/Glendinning BCNF robust-chaos inequality gates, noncontinuous/nontransversal refusal, targeted period-prefix sweep verification, a finite-time Lyapunov/high-period screen for robust-chaos candidates, and a thesis-script boost sanity check that records period-doubling without relabelling it as scalar Farey period adding. |
| Codim-2 curve tracking | Confirm stitched curves follow the expected slice candidates and preserve source/provenance metadata |
| Adaptive 2D refinement | Analytic circular-boundary discrete map (`f(x,p) = x` inside `p₁² + p₂² < R²`, `f(x,p) = −x` outside; exact period-1/period-2 classification with zero closure error): verified period 1 at origin, period 2 at corner (0.5,0.5); strict budget never exceeded (tight budget stops all refinement, medium budget uses exactly what it consumes); deterministic replay (identical sample/cell/segment vectors on two independent runs); quadtree tiling: total leaf-cell area = domain area to 10⁻¹⁰, all sample indices valid, depth ≤ `max_depth`; `max_depth` constructor and wire-decoder guards enforce safe lattice range (`0..30`) with explicit overflow errors; uninspected epistemic status is explicit (`terminal = :uninspected`) for both budget-limited and max-depth-limited centre skips while `budget_exhausted` remains budget-only; boundary-segment monotonicity (finer budget → ≥ as many segments); canonical key ordering (`key_a ≤ key_b`); serialization round-trip (all fields bitwise equal); malformed-format rejection; cache deduplication (unique-coordinate count == budget used); CPU backend provenance. |
| Codim-2 normal-form classification | Constructed cusp, generalized-flip (designed coefficient sign on each side) and Bautin fixtures return their known coefficients and criticality; a deliberately degenerate cusp returns `:degenerate`; detector-attached points carry their reduction; `codim2-normal-form-v1` and `codim2-special-point-v2` round-trip. Cross-tool: MatContM 5.4 locates CP and GPD on the same two fixtures, matched bijectively to within 1e-6 (thesis artifact `t12x`). Physical grounding is the refusal direction — buck operating points that are not organising points return named unavailable statuses (`not_critical`, `multipliers_unavailable`, `critical_eigenvector_unavailable`, `reduction_unavailable`) and no coefficient |
| Filippov grazing and sliding | Closed-form harmonic impact oscillator guard derivatives (`g̈ = 1`, and `g̈ = 4` for the non-unit-speed `ω = 2` check) and located grazing point at `t = π`; two-parameter grazing locus across the tested `ω` range; designed attracting/repelling sliding segments from the two one-sided normal velocities; a buck ON-flow consistency check near the skipped-cycle map border; degenerate tangencies retained as `:degenerate` rather than promoted to generic grazing. The COCO hspo cross-tool row remains an explicit pending gate until an external reference run is recorded |
| Auto-calibrated reconnaissance | Analytic fixture separating a Newton-verified closure scale from an aperiodic recurrence scale by one decade: the calibrator must place the effective threshold between them, keep the periodic endpoint periodic and the rotation endpoint non-periodic, and refuse explicitly when the scales cannot separate (window recovery then skipped, certificates inconclusive). Both physical directions are gated on the Vilnius pair: on the window-free chaotic band an uncalibrated `1e-3` admits false closures and phantom windows while the derived threshold admits none, and in the windowed regime the same calibration still recovers the true stable low-period windows. Scales are compared as closure ratios, the units `recon_precision` governs |
| Hardware acceptance | Constructed route inside a constructed certified band accepts with zero mismatches; the same route shifted beyond the margin rejects with the offending observation named; underdetermined axis calibration returns `:refused` rather than forcing an alignment; missing margin evidence stays inconclusive instead of accepting; `hardware-acceptance-v1` round-trips. Physical: the Vilnius 2023 route against the certified band records the expected rejection, with the `a = 0.2` observation shifted by 0.1125 against a local margin of 0.0875 |
| Cross-validation against DynamicalSystems.jl | Exact references: the logistic map at `r = 4` (`ln 2`), the Arnold cat map (`±ln((3+√5)/2)`), the Hénon and Ikeda exponent sums (`ln b`, `2 ln u`), stable Hénon orbits from closed-form multipliers, the Lorenz exponent sum and zero exponent, and the Floquet exponents of a stable Rössler cycle from an independent monodromy integration. DynamicsKit and ChaosTools agree on every map spectrum to `1e-10`; on the Lorenz sum DynamicsKit is within about `1e-8` and ChaosTools within about `4e-6`. Section crossings agree with `PoincareMap` to `1e-10`. Periodic-orbit counts of the Hénon map up to period 4 match a certified interval enclosure (`ChaosTools.fixedpoints`) for both `find_periodic_skeleton` and the Davidchack–Lai search of PeriodicOrbits.jl. Basin fractions of the bistable cubic map match Attractors.jl and the exact half-plane split, and the escaping seeds of the Hénon map at `a = 1.4` (labelled `-1`) match the cells Attractors.jl marks as diverging, cell for cell on a 151 × 151 grid. The comparison exposed a bias in the largest-exponent estimators, which restarted the separation after the transient; it is fixed in 0.6.0 (`dynamicalsystems` target) |
| Cache fingerprinting | Confirm implementation/schema/input changes invalidate stale artifacts |

## Cross-method validation workflow

```mermaid
flowchart TD
    A[Run brute-force sweep] --> B[Run continuation or atlas]
    B --> C[Overlay stable branches with attractor cloud]
    C --> D[Inspect residuals and multipliers]
    D --> E{Period 0 or gaps?}
    E -->|yes| F[Inspect status, closure confidence, Lyapunov, crossings]
    F --> G[Increase iterations or refine windows]
    E -->|no| H[Run targeted benchmark or save result]
    G --> C
```

## Documentation validation

Docs are Markdown-only and do not require Julia tests when they are the only changes. Still check:

- relative links point to existing files;
- code snippets use current constructor/function names;
- benchmark commands run from the repository root;
- internal-only planning notes are not linked from public user docs.

## Reproducibility checklist

For a result used in a report, paper figure, or comparison, record:

- commit hash or implementation fingerprint;
- Julia version;
- thread count;
- system constructor and constructor options;
- full base parameter vector;
- analysis config;
- solver and tolerances for ODEs;
- initial conditions or multiseed list;
- cache settings;
- output file path if saved;
- diagnostic summaries and warnings.

## When to rerun at higher fidelity

Rerun with stricter settings when:

- closure confidence is low near a claimed period boundary;
- residual norms are large;
- multiplier moduli are close to the unit circle;
- period `0` cells drive the conclusion;
- ODE crossing diagnostics show insufficient crossings or solver failures;
- switching guard distances are near tolerance;
- fixed-seed and neighbor-seeded maps disagree in a scientifically important region;
- multistability flags appear near the claimed regime.
