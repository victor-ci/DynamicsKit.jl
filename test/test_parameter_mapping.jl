# Freezes the public param-vector mapping API.

@testset "parameter mapping API" begin
    @testset "inject_param non-mutating + linked" begin
        base = [1.0, 2.0, 3.0, 4.0]
        out = inject_param(base, 2, 9.0, [4])
        @test out == [1.0, 9.0, 3.0, 9.0]
        @test base == [1.0, 2.0, 3.0, 4.0]  # not mutated
        @test length(out) == length(base)
        @test inject_param(base, 1, 5.0) == [5.0, 2.0, 3.0, 4.0]   # default empty linked
        # widened public contract: accepts any AbstractVector{<:Real}, returns mutable Vector{Float64}
        sv = inject_param(SVector(1.0, 2.0, 3.0), 2, 9.0)
        @test sv == [1.0, 9.0, 3.0] && sv isa Vector{Float64}
        @test inject_param(1:3, 1, 9.0) == [9.0, 2.0, 3.0]         # integer range input
    end

    three = DiscreteMap((x, p) -> SVector(p[1] * x[1] + p[2] + p[3]), 1, [:a, :b, :c], "Three parameters")
    three_defaults = DiscreteMap(three.f, 1, [:a, :b, :c], "Two defaults"; default_params=[NaN, 2.0, 3.0])
    message(call) = try call(); "" catch err; err isa ArgumentError ? err.msg : rethrow() end

    @testset "given values, then defaults, then an error" begin
        sweep(; kwargs...) = BruteForceConfig(; param_min=0.0, param_max=1.0, kwargs...)
        @test build_sweep_params(three, sweep(param_index=2, fixed_params=[1.0, 1.0, 1.0]), 5.0) == [1.0, 5.0, 1.0]
        @test build_sweep_params(three_defaults, sweep(), 7.0) == [7.0, 2.0, 3.0]
        @test build_sweep_params(three_defaults, sweep(fixed_params=[1.0, 9.0]), 7.0) == [7.0, 9.0, 3.0]
        @test build_sweep_params(three, sweep(linked_param_indices=[2, 3]), 7.0) == [7.0, 7.0, 7.0]
        @test build_sweep_params(three, sweep(fixed_params=[1.0, 1.0, 1.0, 4.0]), 7.0) == [7.0, 1.0, 1.0, 4.0]
        text = message(() -> build_sweep_params(three, sweep(param_index=2), 7.0))
        @test occursin("no value for a, c.", text) && occursin("[a, b, c]", text)
        @test occursin("no value for a.", message(() -> build_sweep_params(three_defaults, sweep(param_index=2), 7.0)))
        @test occursin("index 4 is outside the 3 parameters",
                       message(() -> build_sweep_params(three_defaults, sweep(param_index=4), 7.0)))
        fixed = [1.0, 1.0, 1.0]
        build_sweep_params(three, sweep(fixed_params=fixed), 7.0)
        build_sweep_params(three_defaults, sweep(), 7.0)
        @test fixed == [1.0, 1.0, 1.0] && isequal(three_defaults.default_params, [NaN, 2.0, 3.0])
    end

    @testset "build_basins_params" begin
        basins(; kwargs...) = BasinsConfig(; bif_param=0.3, x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, kwargs...)
        @test build_basins_params(three_defaults, basins()) == [0.3, 2.0, 3.0]
        @test build_basins_params(three, basins(param_index=2, fixed_params=[1.0, 1.0, 1.0])) == [1.0, 0.3, 1.0]
        @test occursin("no value for b, c.", message(() -> build_basins_params(three, basins())))
    end

    @testset "incomplete parameters give the same result or error in every analysis" begin
        henon, full = henon_map(), [1.4, 0.3]
        lyapunov(; kwargs...) = LyapunovConfig(; param_min=1.0, param_max=1.4, param_steps=2, iterations=400, kwargs...)
        @test lyapunov_diagram(henon, lyapunov()).exponents ==
              lyapunov_diagram(henon, lyapunov(fixed_params=full)).exponents
        @test lyapunov_diagram(henon, lyapunov(iterations=20_000)).exponents[end] ≈ 0.419 atol = 0.01
        spectrum = LyapunovSpectrumConfig(steps=200, transient=50)
        @test lyapunov_spectrum(henon, spectrum; params=[1.4]).exponents ==
              lyapunov_spectrum(henon, spectrum; params=full).exponents
        settings = ContinuationConfig(p_min=0.0, p_max=1.4)
        states(params) = [(pt.param, pt.x1) for pt in branch_points(continuation_branch(henon, settings; params))]
        @test states([0.1]) == states([0.1, 0.3])

        own = DiscreteMap((x, p) -> SVector(1 - p[1] * x[1]^2 + x[2], p[2] * x[1]), 2, [:a, :b], "Own map")
        sweep = BruteForceConfig(param_min=0.2, param_max=0.21, param_steps=1)
        in_b = BruteForceConfig(param_min=0.2, param_max=0.21, param_steps=1, param_index=2)
        @test occursin("no value for a.", message(() -> states(Float64[])))
        @test occursin("no value for a.", message(() -> find_periodic_skeleton(own, [1], 0.2; param_index=2)))
        @test occursin("no value for a.", message(() -> brute_force_diagram(own, in_b)))

        curve = Codim2Config(continuation=ContinuationConfig(p_min=0.2, p_max=1.0), second_min=0.2, second_max=0.3,
            second_steps=1, primary_seed_values=[0.3, 0.3], engine=:defining_system)
        @test occursin("no value for a.", message(() -> codim2_curve(henon, curve; initial_point=[0.6, 0.2])))
        failed = message(() -> component_monte_carlo(v -> (boost_converter(), [1.4, 10.0, v.a / v.b]),
                                                     [(a=0.0, b=0.0)]; initial_points=[[15.0, 1.0]]))
        @test occursin("not finite", failed)
        branch = continuation_branch(own, settings, 2; params=[0.6, 0.3], initial_point=[1.0, 0.1])
        basins = BasinsConfig(bif_param=0.2, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)
        plane = BifurcationMapConfig(a_min=0.0, a_max=1.0, b_min=0.0, b_max=1.0, a_index=1, b_index=3)
        for call in (() -> brute_force_diagram(own, sweep),
                     () -> lyapunov_diagram(own, lyapunov()),
                     () -> lyapunov_spectrum(own, spectrum; params=[1.4]),
                     () -> continuation_branch(own, settings; params=[0.1]),
                     () -> find_periodic_skeleton(own, [1], 0.2),
                     () -> continuation_atlas(own, AtlasConfig(brute_force=sweep, continuation=settings)),
                     () -> bifurcation_map(three, plane),
                     () -> lyapunov_field(three, plane),
                     () -> basins_of_attraction(own, basins),
                     () -> codim2_curve(three, Codim2Config(continuation=settings, second_param_index=3,
                         second_min=0.1, second_max=0.2, second_steps=1); params=[0.1]),
                     () -> branch_reachability(own, [branch], BranchReachabilityConfig(param_samples=[0.2],
                         x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0)),
                     () -> classify_operating_point(own, [1.4]; initial_point=[0.1, 0.1]),
                     () -> noise_regime(own, [1.4], CycleNoise(:a, 1e-3); initial_point=[0.1, 0.1]),
                     () -> map_normal_form(own, :pd, [0.5, 0.1], [0.3]),
                     () -> branch_stability(own, [0.5, 0.1], [0.3], 1),
                     () -> branch_plot_traces(own, branch; params=[0.1]))
            @test occursin("no value for b.", message(call))
        end
    end

    @testset "a flow uses its default parameters in a sweep" begin
        function lorenz!(du, u, p, t)
            du[1] = p[2] * (u[2] - u[1])
            du[2] = u[1] * (p[1] - u[3]) - u[2]
            du[3] = u[1] * u[2] - 8 / 3 * u[3]
            return nothing
        end
        section = PoincareSection((u, t, integrator) -> u[3] - 165; direction=:down, projection=[1, 2],
                                  template=[0.0, 0.0, 165.0])
        lorenz = ContinuousODE(lorenz!, 3, section, [:rho, :sigma], "Lorenz"; tspan_hint=1.0,
                               default_initial_state=[10.0, 10.0, 165.0], default_params=[160.0, 10.0])
        sweep(fixed) = brute_force_diagram(lorenz, BruteForceConfig(param_min=160.0, param_max=161.0, param_steps=1,
                                                                    iterations=20, transient=10, fixed_params=fixed))
        @test size(sweep(Float64[]).points, 1) == 20
        @test sweep(Float64[]).points == sweep([160.0, 10.0]).points
    end

    @testset "a flow without defaults names the missing parameters" begin
        flow = ContinuousODE((du, u, p, t) -> (du[1] = u[2]; du[2] = -p[1] * u[1] - p[2] * u[2]; nothing), 2,
            PoincareSection((u, t, integrator) -> u[2]; direction=:up, projection=[1], template=[0.0, 0.0]),
            [:k, :d], "Oscillator"; tspan_hint=10.0, default_initial_state=[1.0, 0.0])
        settings = ContinuationConfig(p_min=0.5, p_max=1.5)
        for call in (() -> continuation_branch(flow, settings; params=[1.0]),
                     () -> collect_poincare_points(flow, [1.0]; crossings=2),
                     () -> detect_continuous_poincare_period(flow, [1.0]; transient=2, max_period=2, precision=1e-3),
                     () -> poincare_projected(flow, [1.0], [1.0]),
                     () -> classify_operating_point(flow, [1.0]),
                     () -> phase_portrait(flow, PhasePortraitConfig(); params=[1.0]),
                     () -> power_spectrum(flow, PowerSpectrumConfig(); params=[1.0]))
            @test occursin("no value for d.", message(call))
        end
        @test occursin("no value for k.", message(() -> continuation_branch(flow, settings; params=[NaN, 0.1])))
        outside = ContinuationConfig(p_min=0.5, p_max=1.5, param_index=3)
        @test occursin("index 3 is outside", message(() -> continuation_branch(flow, outside; params=[1.0, 0.1])))
        @test occursin("index 3 is outside",
                       message(() -> continuation_branches(flow, outside, [1]; skeleton_params=[1.0],
                                                           params=[1.0, 0.1])))
    end

    @testset "linked parameters and unnamed parameters need no value" begin
        rossler = rossler_oscillator()
        linked = ContinuousODE(rossler.f, 3, rossler.section, rossler.param_names, "Linked"; rossler.tspan_hint,
            rossler.default_initial_state, default_params=[0.1, NaN, 2.5])
        settings = ContinuationConfig(p_min=0.09, p_max=0.11, linked_param_indices=[2], max_steps=5,
                                      newton_tol=1e-8, ode_jacobian_method=:variational)
        states(sys, params) = [(q.param, q.x1) for q in branch_points(continuation_branch(sys, settings; params))]
        @test states(linked, Float64[]) == states(linked, [0.1, 0.1, 2.5])

        unnamed = DiscreteMap((x, p) -> SVector(p[1] * x[1] * (1 - x[1])), 1, Symbol[], "Unnamed")
        orbits = find_periodic_skeleton(unnamed, [1], 3.0; search_min=[0.1], search_max=[1.0])
        @test any(orbit -> isapprox(orbit.point, [2 / 3]; atol=1e-8), orbits)
        basins(params) = BasinsConfig(; bif_param=3.2, param_index=2, fixed_params=params,
                                      x_min=0.1, x_max=0.9, y_min=0.1, y_max=0.9, x_steps=2, y_steps=2)
        planar = DiscreteMap((x, p) -> SVector(p[2] * x[1] * (1 - x[1]), p[1] * x[2]), 2, Symbol[], "Unnamed plane")
        @test basins_of_attraction(planar, basins([0.5])).periodicity ==
              basins_of_attraction(planar, basins([0.5, 0.0])).periodicity
    end

    @testset "defaults of the built-in systems equal the values in their equations" begin
        state(sys) = sys isa DiscreteMap ? SVector{sys.dim}(range(0.4, 0.7; length=sys.dim)) : sys.default_initial_state
        step(sys::DiscreteMap, p) = sys.f(state(sys), p)
        step(sys::ContinuousODE, p) = (du = zeros(sys.dim); sys.f(du, state(sys), p, 0.0); du)
        first_values = [henon_map(b=0.2) => 1.4, ikeda_map(a=0.3, b=5.0) => 0.9, buck_voltage_mode() => 24.0,
                        boost_converter() => 2.0, boost_converter(T=9e-5, clock_parameter=true) => 2.0,
                        switching_map(boost_converter_description(T=9e-5, clock_parameter=true)) => 2.0,
                        cuk_converter(Vin=20.0, R=9.0) => 3.0, sepic_converter(Vin=20.0, R=9.0) => 5.0,
                        vilnius_oscillator() => 0.2, rossler_oscillator() => 0.2, memristive_diode_bridge() => 0.005]
        for (sys, value) in first_values
            @test length(sys.default_params) == length(sys.param_names)
            @test step(sys, [value]) == step(sys, [value; sys.default_params[2:end]])
        end
    end

    @testset "basins_ic_template validation" begin
        sys = henon_map()                                          # DiscreteMap, dim 2
        grid = (x_min=-1.0, x_max=1.0, y_min=-1.0, y_max=1.0, bif_param=0.0)
        t = basins_ic_template(sys, BasinsConfig(; x_index=1, y_index=2, grid...))
        @test t isa SVector && length(t) == 2 && all(==(0.0), t)
        @test_throws ArgumentError basins_ic_template(sys, BasinsConfig(; x_index=1, y_index=1, grid...))
        @test_throws ArgumentError basins_ic_template(sys, BasinsConfig(; x_index=1, y_index=2, ic_template=[0.0], grid...))
    end

    @testset "map template + write indices" begin
        ab = (a_min=0.0, a_max=1.0, b_min=0.0, b_max=1.0)         # required BifurcationMapConfig fields
        c = BifurcationMapConfig(; a_index=1, b_index=3, ab...)
        @test map_param_template(three_defaults, c)[2] == 2.0
        @test_throws ArgumentError map_param_template(three, c)
        c = BifurcationMapConfig(; a_index=2, b_index=5, base_params=[1.0, 1.0, 1.0, 1.0, 1.0], ab...)
        @test map_a_write_indices(c) == [2]
        @test map_b_write_indices(c) == [5]
    end

    @testset "buffer form is allocation-free + equivalent" begin
        ab = (a_min=0.0, a_max=1.0, b_min=0.0, b_max=1.0)
        c = BifurcationMapConfig(; a_index=1, b_index=2, base_params=[0.0, 0.0, 9.0],
                                 a_linked_param_indices=[3], ab...)
        t  = map_param_template(three, c)
        ai = map_a_write_indices(c)
        bi = map_b_write_indices(c)
        @test ai == [1, 3]
        buf = similar(t)
        map_params_from_buffer!(buf, t, ai, bi, 4.0, 7.0)            # warmup in-place form
        map_params_from_template(t, ai, bi, 4.0, 7.0)               # warmup allocating form
        # Version-stable expression of the allocation-free invariant: the in-place buffer form must
        # allocate strictly less than the allocating template form (which copies a vector each call).
        @test (@allocated map_params_from_buffer!(buf, t, ai, bi, 4.0, 7.0)) <
              (@allocated map_params_from_template(t, ai, bi, 4.0, 7.0))
        expected = build_map_params(three, c, 4.0, 7.0)
        @test buf == expected
        @test map_params_from_template(t, ai, bi, 4.0, 7.0) == expected
        @test t == [0.0, 0.0, 9.0]                                # template not mutated by template form
    end

end
