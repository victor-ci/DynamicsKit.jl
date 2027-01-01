@testset "Brute-force diagrams" begin
    @testset "Atlas config scaffold and orbit helpers" begin
        atlas = AtlasConfig()
        @test atlas.max_period == 4
        @test isempty(atlas.periods)
        @test atlas.threaded isa Bool
        @test atlas.cache_enabled

        sys = henon_map()
        sampled = DynamicsKit._sample_discrete_orbit(
            sys,
            [0.3];
            initial_point=[0.1, 0.1],
            iterations=20,
            transient=10
        )
        @test sampled.valid
        @test !sampled.diverged
        @test length(sampled.points) == 10
        @test all(length(point) == 2 for point in sampled.points)

        closure = DynamicsKit._orbit_closure_errors(sampled.points, 3)
        geom = DynamicsKit._orbit_geometry_summary(sampled.points)
        @test length(closure) == 3
        @test all(isfinite, closure)
        @test length(geom.center) == 2
        @test length(geom.span) == 2
        @test all(geom.span .>= 0.0)

        osc = radial_oscillator()
        section_orbit = DynamicsKit._sample_continuous_poincare_orbit(
            osc,
            [0.36];
            initial_point=copy(osc.default_initial_state),
            crossings=8,
            transient=4,
            reltol=1e-8,
            abstol=1e-8
        )
        @test section_orbit.valid
        @test !section_orbit.diverged
        @test length(section_orbit.points) == 8
        @test length(section_orbit.final_point) == 1
        @test DynamicsKit._orbit_closure_errors(section_orbit.points, 2)[1] < 1e-2
    end

    @testset "Hénon map brute force" begin
        sys = henon_map()
        config = BruteForceConfig(
            param_min = 0.0,
            param_max = 1.4,
            param_steps = 50,
            iterations = 200,
            transient = 150
        )

        result = brute_force_diagram(sys, config)

        @test result isa BruteForceResult
        @test result.system_name == "Hénon"
        @test result.param_name == :a
        @test length(result.params) == size(result.points, 1)
        @test size(result.points, 2) == 2
        @test length(result.params) > 0

        # Check parameter range is correct
        @test minimum(result.params) >= 0.0
        @test maximum(result.params) <= 1.4

        # At low a values, the attractor should have bounded x values
        low_a_idx = result.params .< 0.3
        if any(low_a_idx)
            @test all(abs.(result.points[low_a_idx, 1]) .< 5.0)
        end
    end

    @testset "Continuous period detection preserves interrupts" begin
        interrupted = ContinuousODE(
            (du, u, p, t) -> throw(InterruptException()),
            1,
            PoincareSection(
                (u, t, integrator) -> u[1];
                direction=:up,
                projection=[1],
                template=[0.0],
            ),
            [:p],
            "Interrupt fixture";
            default_initial_state=[1.0],
            default_params=[0.0],
        )
        @test_throws InterruptException DynamicsKit._detect_continuous_poincare_period(
            interrupted,
            [0.0];
            initial_point=[1.0],
            transient=1,
            max_period=2,
            precision=1e-3,
            projected=true,
        )
    end

    @testset "The transient must leave iterations to record" begin
        for sys in (henon_map(), rossler_oscillator())
            config = BruteForceConfig(param_min=1.0, param_max=1.1, param_steps=2, iterations=50, transient=50)
            @test_throws ArgumentError brute_force_diagram(sys, config)
            @test_throws ArgumentError continuation_atlas(sys, AtlasConfig(periods=[1], brute_force=config))
        end
    end

    @testset "Brute force with custom initial point" begin
        sys = henon_map()
        config = BruteForceConfig(param_min=0.5, param_max=1.0, param_steps=10,
                                  iterations=50, transient=30)
        result = brute_force_diagram(sys, config; initial_point=[0.1, 0.1])
        @test length(result.params) > 0
    end

    @testset "Continuous-time brute force via Poincaré section" begin
        sys = radial_oscillator()
        config = BruteForceConfig(
            param_min = 0.2,
            param_max = 0.5,
            param_steps = 6,
            iterations = 60,
            transient = 30
        )

        result = brute_force_diagram(sys, config)

        @test result isa BruteForceResult
        @test result.system_name == "Radial Oscillator"
        @test size(result.points, 2) == 1
        @test length(result.params) == size(result.points, 1)
        @test length(result.params) > 0
        @test all(result.points[:, 1] .< 0.0)
        @test all(isfinite.(result.points))
    end

    @testset "Linked brute-force parameters co-vary with the primary sweep" begin
        sys = colpitts_dynamic_beta_oscillator()
        config = BruteForceConfig(
            param_min = 35e-9,
            param_max = 45e-9,
            param_steps = 4,
            iterations = 12,
            transient = 6,
            param_index = 1,
            fixed_params = copy(sys.default_params),
            linked_param_indices = [2]
        )

        params = [build_sweep_params(sys, config, value) for value in (35e-9, 40e-9, 45e-9)]
        @test all(isapprox(p[1], p[2]; atol=0, rtol=0) for p in params)

        result = brute_force_diagram(sys, config; initial_point=copy(sys.default_initial_state), reltol=1e-7, abstol=1e-7)
        @test result isa BruteForceResult
        @test result.param_name == :C1
        @test length(result.params) > 0
        @test size(result.points, 2) == 2
    end

    @testset "On-section initial states are warmed off the section" begin
        sys = radial_oscillator()
        warmed = DynamicsKit._warmup_from_section(
            sys,
            [1.0, 0.0],
            [0.3];
            min_crossing_time=1e-6
        ).state

        @test length(warmed) == 2
        @test abs(sys.section.condition(warmed, 0.0, nothing)) > 1e-10
    end

    @testset "No return is skipped when returns are fast" begin
        μ = 0.05
        point = [-sqrt(μ)]
        # One turn takes 2π / speed time units.
        for speed in (1.0, 3e5, 5e5, 1e6, 1e9), (direction, turns) in ((:up, 1.0), (:both, 0.5))
            sys = radial_oscillator(; speed, direction)
            multiplier = exp(-4π * μ * turns)
            _, jacobian, found = DynamicsKit._poincare_return_variational(sys, point, [μ]; period=2)
            @test found
            @test jacobian[1, 1] ≈ multiplier^2 rtol = 1e-4
            moved, _ = DynamicsKit._poincare_projected(sys, 1.001point, [μ])
            @test abs(abs(moved[1]) - sqrt(μ)) ≈ 0.001sqrt(μ) * multiplier rtol = 1e-2
            estimate = DynamicsKit._estimate_continuous_poincare_largest_lyapunov(sys, [μ], [point[1], 0.0], 0, 5,
                1e-5, 1e6; solver=DynamicsKit.Tsit5(), reltol=1e-9, abstol=1e-9)
            @test estimate.exponent ≈ log(multiplier) rtol = 1e-2
        end
        for speed in (1.0, 1e6, 1e9)
            # The orbit rises above this section for only 2 % of a turn.
            angle = 0.063
            grazing = radial_oscillator(; speed, level=sqrt(μ) * cos(angle))
            start = [-sqrt(μ) * sin(angle)]
            for solver in (DynamicsKit.Tsit5(), DynamicsKit.Vern9(), select_ode_solver("auto"))
                _, jacobian, _ = DynamicsKit._poincare_return_variational(grazing, start, [μ]; solver)
                @test jacobian[1, 1] ≈ exp(-4π * μ) rtol = 1e-3
            end

            sys = radial_oscillator(; speed)
            for initial_point in ([point[1], 0.0], [0.0, sqrt(μ)])
                portrait = phase_portrait(sys, PhasePortraitConfig(time_stop=5.9 * 2π / speed, poincare_crossings=20);
                    params=[μ], initial_point)
                @test size(portrait.poincare_points, 1) == (initial_point[2] == 0 ? 5 : 6)
            end
            estimate = DynamicsKit._estimate_variational_continuous_lyapunov(sys, [μ], [0.0, sqrt(μ)], 0, 5, 1e6;
                solver=DynamicsKit.Tsit5(), reltol=1e-9, abstol=1e-9)
            @test estimate.exponent ≈ -2μ * speed rtol = 1e-3
        end
    end

    @testset "_detect_period boundary and amplitude scaling" begin
        # Period exactly equal to max_period must be detectable when the caller supplies
        # at least max_period + 1 iterates.
        period4_orbit = [SVector(0.0), SVector(0.25), SVector(0.5), SVector(0.75), SVector(0.0)]
        @test DynamicsKit._detect_period(period4_orbit, 4, 1e-8) == 4

        # A shorter orbit (only max_period entries) still detects sub-max periods, but
        # cannot detect period == max_period — the loop bound clamps to length(orbit) - 1.
        period4_short = period4_orbit[1:4]
        @test DynamicsKit._detect_period(period4_short, 4, 1e-8) == 0

        # Atlas-style call (max_period == length(orbit)) is exhaustive within the window
        # and must not index out of bounds. Period 2 within a 4-element window.
        period2_window = [SVector(1.0), SVector(-1.0), SVector(1.0), SVector(-1.0)]
        @test DynamicsKit._detect_period(period2_window, 4, 1e-8) == 2

        # Amplitude-scaled tolerance: a large-amplitude orbit with the same relative
        # closure error is still detected (an absolute-tolerance comparison would
        # reject it: the absolute closure error here is ~1e-4 * 1e6 ≈ 100).
        big_amp = 1e6
        period3_big = [
            SVector(big_amp),
            SVector(2 * big_amp),
            SVector(3 * big_amp),
            SVector(big_amp + 1e-4 * big_amp),  # closes within 1e-4 relative tolerance
        ]
        @test DynamicsKit._detect_period(period3_big, 3, 1e-3) == 3

        # Small-amplitude orbits must NOT false-positive at the loose end: a clearly
        # non-closing small orbit still reports chaotic.
        small_chaotic = [SVector(0.1), SVector(0.2), SVector(-0.3), SVector(0.5)]
        @test DynamicsKit._detect_period(small_chaotic, 3, 1e-6) == 0

        # Per-pair scaling sanity: an orbit that starts near the origin and visits
        # large intermediate amplitudes still detects its true period as long as
        # the closure error is small relative to the comparison pair. Each
        # T-comparison uses max(norm(orbit[1]), norm(orbit[T+1]), 1).
        small_to_large = [
            SVector(1e-3),
            SVector(2.0),
            SVector(-1.5),
            SVector(1e-3 + 1e-4),  # closes to orbit[1] within relative precision
        ]
        @test DynamicsKit._detect_period(small_to_large, 3, 1e-3) == 3

        # Per-pair scaling must NOT false-positive when the two comparison points
        # are at very different magnitudes (e.g. orbit[1] small, orbit[T+1] large)
        # but obviously not close. A naive "scale by max magnitude in the window"
        # rule would inflate the threshold here and mis-classify; per-pair scaling
        # keeps the comparison local to the two endpoints.
        not_closing = [SVector(1e-3), SVector(1.0), SVector(-1.0), SVector(50.0)]
        @test DynamicsKit._detect_period(not_closing, 3, 1e-3) == 0
    end

    @testset "Basins detect period exactly equal to max_period" begin
        # Period-4 rotation: f(x) = SVector(mod(x[1] + 0.25, 1.0), 0.0). Every IC
        # cycles through 4 distinct values in x[1]. With max_period = 4 this must
        # be detected — the orbit window has to cover a full period plus closure.
        rot4 = DiscreteMap(
            (x, p) -> SVector(mod(x[1] + 0.25, 1.0), 0.0),
            2,
            [:p],
            "Period-4 Rotation"
        )
        config = BasinsConfig(
            bif_param = 0.0,
            max_period = 4,
            precision = 1e-8,
            iterations = 50,
            x_min = 0.1, x_max = 0.9, x_steps = 4,
            y_min = 0.0, y_max = 0.0, y_steps = 0
        )
        result = basins_of_attraction(rot4, config)
        @test all(result.periodicity .== 4)
    end

    @testset "Basins label diverging seeds -1" begin
        henon = henon_map()
        config(cutoff) = BasinsConfig(bif_param=1.4, fixed_params=[1.4, 0.3], x_min=-2.0, x_max=2.0, x_steps=30,
            y_min=-2.0, y_max=2.0, y_steps=30, max_period=8, iterations=300, divergence_cutoff=cutoff)
        basins = basins_of_attraction(henon, config(Inf))
        @test basins.periodicity[end, end] == -1
        @test any(==(0), basins.periodicity)
        @test basins_of_attraction(henon, config(1e3)).periodicity == basins.periodicity
        @test_throws AssertionError BasinsConfig(bif_param=1.4, x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, max_period=0)

        # u1' = k u1 on the section u2 = 0: -1 past the cutoff, 0 without one while still finite.
        spiral = ContinuousODE(
            (du, u, p, t) -> (du[1] = p[1] * u[1]; du[2] = -u[3]; du[3] = u[2]; nothing), 3,
            PoincareSection((u, t, i) -> u[2]; direction=:up, projection=[1, 3], template=[0.0, 0.0, 0.0],
                            constant_normal=[0.0, 1.0, 0.0]),
            [:k], "Spiral"; default_initial_state=[1.0, 0.0, 1.0], default_params=[1.0])
        flow_config(k, cutoff) = BasinsConfig(bif_param=k, fixed_params=[k], x_min=0.5, x_max=1.0, x_steps=1,
            y_min=0.5, y_max=1.0, y_steps=1, x_index=1, y_index=3, ic_template=[0.0, 0.0, 0.0],
            max_period=2, iterations=10, divergence_cutoff=cutoff)
        @test all(==(-1), basins_of_attraction(spiral, flow_config(1.0, 1e3)).periodicity)
        @test all(==(0), basins_of_attraction(spiral, flow_config(1.0, Inf)).periodicity)
        @test all(==(1), basins_of_attraction(spiral, flow_config(-1.0, 1e3)).periodicity)
    end
end
