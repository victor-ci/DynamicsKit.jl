@testset "Cross-validation against DynamicalSystems.jl" begin
    import DynamicalSystemsBase as DSB
    import ChaosTools
    import Attractors
    import PeriodicOrbits
    import PredefinedDynamicalSystems
    using LinearAlgebra: eigvals, norm, I
    using Statistics: mean
    using Dates: DateTime

    Systems = PredefinedDynamicalSystems.Systems
    logistic = DiscreteMap((x, p) -> SVector(p[1] * x[1] * (1 - x[1])), 1, [:r], "Logistic")
    catmap = DiscreteMap((x, p) -> SVector(mod(2x[1] + x[2], 1.0), mod(x[1] + x[2], 1.0)), 2, [:k], "Cat")
    henon = henon_map()
    ikeda = ikeda_map()
    rossler = rossler_oscillator()
    lorenz = ContinuousODE(
        (du, u, p, t) -> (du[1] = p[1] * (u[2] - u[1]); du[2] = u[1] * (p[2] - u[3]) - u[2];
                          du[3] = u[1] * u[2] - p[3] * u[3]; nothing),
        3, PoincareSection((u, t, i) -> u[3] - 27.0; direction=:up, projection=[1, 2],
                           template=[0.0, 0.0, 27.0], constant_normal=[0.0, 0.0, 1.0]),
        [:σ, :ρ, :β], "Lorenz"; default_initial_state=[1.0, 1.0, 1.0], default_params=[10.0, 28.0, 8 / 3])
    cat_λ = log((3 + sqrt(5)) / 2)
    henon_jacobian(x, a, b) = [-2a * x 1.0; b 0.0]

    # Floquet exponents of a stable cycle from a tight return to the section and an independent
    # variational integration of the monodromy matrix over one period.
    function floquet_reference(sys, p, u0)
        pm = to_dynamicalsystem(sys; params=p, initial_state=u0, poincare=true,
                                solver=DynamicsKit.Vern9(), reltol=1e-13, abstol=1e-13, rootkw=(xrtol=1e-14, xatol=1e-14))
        DSB.step!(pm, 300)
        x = copy(DSB.current_state(pm)); t0 = DSB.current_crossing_time(pm)
        DSB.step!(pm)
        period = DSB.current_crossing_time(pm) - t0
        n = sys.dim
        rhs! = function (dz, z, q, t)
            u = z[1:n]; du = similar(u); sys.f(du, u, q, t); dz[1:n] .= du
            A = DynamicsKit.ForwardDiff.jacobian(v -> (o = similar(v); sys.f(o, v, q, t); o), u)
            dz[n+1:end] .= vec(A * reshape(z[n+1:end], n, n))
        end
        sol = DynamicsKit.solve(DynamicsKit.ODEProblem(rhs!, vcat(x, vec(Matrix(1.0I, n, n))), (0.0, period), p),
                                DynamicsKit.Vern9(); reltol=1e-13, abstol=1e-13)
        monodromy = reshape(sol.u[end][n+1:end], n, n)
        return sort(log.(abs.(eigvals(monodromy))) ./ period; rev=true), period, x
    end

    @testset "to_dynamicalsystem" begin
        ds = to_dynamicalsystem(henon; params=[1.4, 0.3], initial_state=[0.1, 0.2])
        @test ds isa DSB.DeterministicIteratedMap
        @test DSB.current_state(ds) == SVector(0.1, 0.2)
        DSB.step!(ds)
        @test DSB.current_state(ds) ≈ henon.f(SVector(0.1, 0.2), [1.4, 0.3])
        @test_throws ArgumentError to_dynamicalsystem(henon; params=Float64[])

        ode = to_dynamicalsystem(rossler)
        @test ode isa DSB.CoupledODEs
        @test DSB.current_parameters(ode) == rossler.default_params

        # A DynamicsKit `:up` section counts crossings with the condition rising through zero.
        pm = to_dynamicalsystem(rossler; poincare=true)
        @test pm isa DSB.PoincareMap
        for _ in 1:5
            DSB.step!(pm)
            u = DSB.current_state(pm)
            du = similar(u); rossler.f(du, u, rossler.default_params, 0.0)
            @test abs(u[2]) < 1e-8
            @test du[2] > 0
        end

        no_normal = ContinuousODE(rossler.f, 3, PoincareSection((u, t, i) -> u[2]), [:a, :b, :c], "NoNormal";
                                  default_params=[0.2, 0.2, 5.7])
        both = ContinuousODE(rossler.f, 3, PoincareSection((u, t, i) -> u[2]; direction=:both, constant_normal=[0.0, 1.0, 0.0]),
                             [:a, :b, :c], "Both"; default_params=[0.2, 0.2, 5.7])
        curved = ContinuousODE(rossler.f, 3, PoincareSection((u, t, i) -> u[2] + u[1]^2; constant_normal=[0.0, 1.0, 0.0]),
                               [:a, :b, :c], "Curved"; default_params=[0.2, 0.2, 5.7])
        @test_throws ArgumentError to_dynamicalsystem(no_normal; poincare=true)
        @test_throws ArgumentError to_dynamicalsystem(both; poincare=true)
        @test_throws ArgumentError to_dynamicalsystem(curved; poincare=true)
    end

    @testset "built-in systems match PredefinedDynamicalSystems" begin
        for _ in 1:20
            x = SVector(randn(), randn())
            @test henon.f(x, [1.4, 0.3]) ≈ Systems.henon_rule(x, [1.4, 0.3], 0) atol = 1e-14
            @test ikeda.f(x, [0.9, 0.4, 6.0]) ≈ Systems.ikedamap_rule(x, [1.0, 0.9, 0.4, 6.0], 0) atol = 1e-14
            u = randn(3); du = similar(u)
            rossler.f(du, u, [0.2, 0.2, 5.7], 0.0)
            @test du ≈ Systems.roessler_rule(u, [0.2, 0.2, 5.7], 0.0) atol = 1e-14
        end
    end

    @testset "largest exponent of maps" begin
        # Logistic map at r = 4: exactly ln 2. Statistical, so a seed-scatter tolerance.
        for method in (:two_trajectory, :variational)
            est = mean(estimate_discrete_map_largest_lyapunov(logistic, [4.0], SVector(0.1 + 0.07k), 500, 50_000,
                                                              1e-8, Inf; method=method).exponent for k in 1:5)
            @test abs(est - log(2)) < 3e-4
        end
        ref = mean(ChaosTools.lyapunov(to_dynamicalsystem(logistic; params=[4.0], initial_state=[0.1 + 0.07k]), 50_000; Ttr=500) for k in 1:5)
        @test abs(ref - log(2)) < 3e-4

        # Cat map: every orbit has the exponent ln((3 + √5)/2), so the estimate is exact up to the
        # orientation of the separation; the transient orients it.
        for method in (:two_trajectory, :variational), steps in (300, 3000)
            r = estimate_discrete_map_largest_lyapunov(catmap, [0.0], SVector(0.31, 0.47), 1000, steps, 1e-8, Inf; method=method)
            @test r.estimation_status == :ok
            @test abs(r.exponent - cat_λ) < 1e-8
        end

        # Stable Hénon fixed point: the exponent is ln |μ_max| of the closed-form orbit.
        a, b = 0.2, 0.3
        x = (-(1 - b) + sqrt((1 - b)^2 + 4a)) / (2a)
        ref = log(maximum(abs.(eigvals(henon_jacobian(x, a, b)))))
        for method in (:two_trajectory, :variational)
            r = estimate_discrete_map_largest_lyapunov(henon, [a, b], SVector(x + 1e-3, b * x), 500, 300, 1e-8, Inf; method=method)
            @test abs(r.exponent - ref) < 1e-6
        end
        @test abs(ChaosTools.lyapunov(to_dynamicalsystem(henon; params=[a, b], initial_state=[x + 1e-3, b * x]), 300; Ttr=500) - ref) < 1e-4

        # A diverging seed: DynamicsKit names the failure. ChaosTools 3.5 returns a bare NaN here,
        # which is the difference the status exists for.
        r = estimate_discrete_map_largest_lyapunov(henon, [1.4, 0.3], SVector(3.0, 3.0), 10, 1000, 1e-8, 1e6)
        @test r.estimation_status == :diverged
        @test isnan(ChaosTools.lyapunov(to_dynamicalsystem(henon; params=[1.4, 0.3], initial_state=[3.0, 3.0]), 1000; Ttr=10))
    end

    @testset "Lyapunov spectra of maps" begin
        spectra(sys, p, x0, n) = (lyapunov_spectrum(sys, LyapunovSpectrumConfig(steps=n, transient=500); params=p, initial_point=x0).exponents,
                                  ChaosTools.lyapunovspectrum(to_dynamicalsystem(sys; params=p, initial_state=x0), n; Ttr=500))
        dk, ct = spectra(catmap, [0.0], [0.31, 0.47], 2000)
        @test dk ≈ [cat_λ, -cat_λ] atol = 1e-10
        @test dk ≈ ct atol = 1e-10

        # Exact sums: |det J| = b for Hénon and u² for Ikeda at every point.
        dk, ct = spectra(henon, [1.4, 0.3], [0.1, 0.1], 20_000)
        @test abs(sum(dk) - log(0.3)) < 1e-10
        @test dk ≈ ct atol = 1e-10
        dk, ct = spectra(ikeda, [0.9, 0.4, 6.0], [0.1, 0.1], 20_000)
        @test abs(sum(dk) - 2log(0.9)) < 1e-10
        @test dk ≈ ct atol = 1e-10

        a, b = 0.2, 0.3
        x = (-(1 - b) + sqrt((1 - b)^2 + 4a)) / (2a)
        dk, _ = spectra(henon, [a, b], [x + 1e-3, b * x], 5000)
        @test dk ≈ sort(log.(abs.(eigvals(henon_jacobian(x, a, b)))); rev=true) atol = 1e-10
    end

    @testset "Lyapunov exponents of flows" begin
        # Lorenz: the exponents sum to the constant divergence -(σ + 1 + β), one exponent is zero.
        p = [10.0, 28.0, 8 / 3]
        dk = lyapunov_spectrum(lorenz, LyapunovSpectrumConfig(transient=50, steps=2000, renorm_dt=1.0);
                               params=p, initial_point=[1.0, 1.0, 1.0]).exponents
        ct = ChaosTools.lyapunovspectrum(to_dynamicalsystem(lorenz; params=p, initial_state=[1.0, 1.0, 1.0]), 2000; Δt=1.0, Ttr=50)
        @test abs(sum(dk) - (-(10 + 1 + 8 / 3))) < 1e-6
        @test abs(sum(ct) - (-(10 + 1 + 8 / 3))) < 1e-5
        @test abs(dk[2]) < 5e-3
        @test abs(dk[1] - ct[1]) < 0.03

        # Stable Rössler cycle: Floquet exponents from the monodromy matrix.
        p = [0.2, 0.2, 2.5]
        ref, period, x = floquet_reference(rossler, p, [1.0, 1.0, 1.0])
        @test abs(ref[1]) < 1e-9
        dk = lyapunov_spectrum(rossler, LyapunovSpectrumConfig(transient=100, steps=2000, renorm_dt=1.0);
                               params=p, initial_point=x, reltol=1e-11, abstol=1e-11).exponents
        ct = ChaosTools.lyapunovspectrum(to_dynamicalsystem(rossler; params=p, initial_state=x, reltol=1e-11, abstol=1e-11),
                                         2000; Δt=1.0, Ttr=100)
        @test maximum(abs.(dk .- ref)) < 2e-3
        @test maximum(abs.(ct .- ref)) < 2e-3

        # Transverse exponent on the return map: per unit time (variational) and per return
        # (two-trajectory, with a perturbation well above the integration error).
        v = DynamicsKit._estimate_variational_continuous_lyapunov(rossler, p, x, 20, 200, Inf;
            solver=DynamicsKit.Tsit5(), reltol=1e-11, abstol=1e-11)
        @test abs(v.exponent - ref[2]) < 1e-8
        r = estimate_continuous_poincare_largest_lyapunov(rossler, p, x, 20, 200, 1e-6, Inf;
            solver=DynamicsKit.Tsit5(), reltol=1e-11, abstol=1e-11)
        @test abs(r.exponent - ref[2] * period) < 1e-4
    end

    @testset "Poincaré section crossings" begin
        p = [0.2, 0.2, 2.5]
        _, _, x = floquet_reference(rossler, p, [1.0, 1.0, 1.0])
        pts = collect_poincare_points(rossler, p; initial_point=x, crossings=5, projected=false,
                                      solver=DynamicsKit.Vern9(), reltol=1e-11, abstol=1e-11)
        @test length(pts) == 5
        pm = to_dynamicalsystem(rossler; params=p, initial_state=x, poincare=true,
                                solver=DynamicsKit.Vern9(), reltol=1e-11, abstol=1e-11)
        for q in pts
            DSB.step!(pm)
            @test norm(q - x) < 1e-10
            @test norm(DSB.current_state(pm) - x) < 1e-10
        end
    end

    @testset "periodic orbits" begin
        # Certified counts: interval root finding encloses every fixed point of f^k in the box.
        p = [1.4, 0.3]
        rule(u, q, n) = SVector(1.0 + u[2] - q[1] * u[1]^2, q[2] * u[1])
        jac(u, q, n) = SMatrix{2, 2}(-2q[1] * u[1], q[2], 1.0, 0.0)
        exact = DSB.DeterministicIteratedMap(rule, SVector(0.1, 0.1), p)
        box = [ChaosTools.interval(-2.0, 2.0), ChaosTools.interval(-0.6, 0.6)]
        kmax = 4
        iterate_k(x, k) = foldl((y, _) -> rule(y, p, 0), 1:k; init=SVector{2}(x))
        minimal_period(x) = findfirst(k -> norm(iterate_k(x, k) - x) < 1e-9, 1:kmax)
        certified = map(1:kmax) do k
            # `fixedpoints` warns when an enclosure is not proven to hold a unique root.
            fp, _, _ = @test_logs min_level=Base.CoreLogging.Warn ChaosTools.fixedpoints(exact, box, jac; order=k)
            prime = count(x -> minimal_period(x) == k, fp)
            @test prime % k == 0
            prime ÷ k
        end
        @test certified == [2, 1, 0, 1]

        found = find_periodic_skeleton(henon, collect(1:kmax), 1.4; params=copy(p),
                                       search_min=[-2.0, -0.6], search_max=[2.0, 0.6], threaded=false)
        @test [count(r -> r.period == k, found) for k in 1:kmax] == certified

        # Davidchack-Lai from PeriodicOrbits.jl, counted by minimal period up to cyclic shifts.
        ds = to_dynamicalsystem(henon; params=p, initial_state=[0.1, 0.1])
        traj, _ = DSB.trajectory(ds, 2000; Ttr=100)
        guesses = PeriodicOrbits.InitialGuess[PeriodicOrbits.InitialGuess(SVector{2}(u), nothing) for u in traj[1:20:end]]
        pos = PeriodicOrbits.periodic_orbits(ds, PeriodicOrbits.DavidchackLai(n=kmax, m=kmax), guesses)
        representatives = Dict{Int, Vector{SVector{2, Float64}}}()
        for po in pos
            u = SVector{2}(po.points[1])
            k = minimal_period(u)
            (k === nothing || !(-2 <= u[1] <= 2 && -0.6 <= u[2] <= 0.6)) && continue
            orbit = [iterate_k(u, j) for j in 0:k-1]
            known = get!(representatives, k, SVector{2, Float64}[])
            any(r -> any(o -> norm(o - r) < 1e-6, orbit), known) || push!(known, u)
        end
        @test [length(get(representatives, k, [])) for k in 1:kmax] == certified
    end

    @testset "basin fractions" begin
        # x' = 1.5x - 0.5x³, y' = 0.5y: stable points (±1, 0) with the exact basin boundary x = 0.
        cubic = DiscreteMap((x, p) -> SVector(1.5 * x[1] - 0.5 * x[1]^3, 0.5 * x[2]), 2, [:p], "CubicBistable")
        branch(x1) = BranchResult(CombinedBranchResult([(param=q, x1=x1, x2=0.0, stable=true) for q in range(0, 1, length=5)], Any[]),
                                  1, "CubicBistable", :p, DateTime(2026, 1, 1))
        nx, ny = 60, 20
        xs = range(-1.5, 1.2, length=nx + 1); ys = range(-0.4, 0.4, length=ny + 1)
        exact_plus = count(>(0), xs) / length(xs)
        sample = branch_reachability(cubic, [branch(1.0), branch(-1.0)],
            BranchReachabilityConfig(param_samples=[0.5], base_params=[0.0], x_min=-1.5, x_max=1.2, x_steps=nx,
                                     y_min=-0.4, y_max=0.4, y_steps=ny, max_period=4, iterations=400, threaded=false)).samples[1]
        @test sample.matched_fractions ≈ [exact_plus, 1 - exact_plus] atol = 1e-12

        # The recurrence mapper may split one attractor into several labels; group them by location.
        grid = (collect(xs), collect(ys))
        boa = Attractors.basins_of_attraction(Attractors.BasinMapRecurrences(to_dynamicalsystem(cubic; params=[0.0]), grid; sparse=false), grid;
                                              show_progress=false)
        basins = Attractors.extract_basins(boa)
        attractors = Attractors.extract_attractors(boa)
        plus_labels = [k for (k, att) in attractors if mean(u[1] for u in att) > 0]
        @test count(in(plus_labels), basins) / length(basins) ≈ exact_plus atol = 1e-12
    end

    @testset "escaping seeds" begin
        # Hénon at a = 1.4: seeds outside the basin of the attractor escape to infinity. On coarser
        # grids the recurrence mapper assigns some escaping seeds to the attractor whose cells they
        # cross on the way out (10 of 3721 seeds on a 61 × 61 grid, none on 151 × 151).
        henon_basins = DynamicsKit.basins_of_attraction(henon, BasinsConfig(bif_param=1.4, fixed_params=[1.4, 0.3],
            x_min=-2.0, x_max=2.0, x_steps=150, y_min=-2.0, y_max=2.0, y_steps=150, max_period=12, iterations=1000))
        grid = (collect(henon_basins.x_grid), collect(henon_basins.y_grid))
        boa = Attractors.basins_of_attraction(Attractors.BasinMapRecurrences(to_dynamicalsystem(henon; params=[1.4, 0.3]), grid;
                                              sparse=false), grid; show_progress=false)
        @test count(==(-1), henon_basins.periodicity) > 0
        @test (henon_basins.periodicity .== -1) == (Attractors.extract_basins(boa) .== -1)
    end
end
