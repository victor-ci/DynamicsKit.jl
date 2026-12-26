@testset "Component tolerance (operating points + circuit Monte Carlo)" begin
    using Statistics: cor, mean, std

    logistic() = DiscreteMap((x, p) -> SVector(p[1] * x[1] * (1 - x[1])), 1, [:r], "Logistic")
    from(x) = [Float64[x]]
    resolved_as(period) = point -> point.period == period
    outcome_fields(result) = [[getfield(point, name) for name in fieldnames(OperatingPointResult)]
                              for point in result.outcomes]
    same_outcomes(a, b) = isequal(outcome_fields(a), outcome_fields(b))

    @testset "stable, chaotic and diverged operating points" begin
        for (r, period) in ((2.8, 1), (3.2, 2), (3.5, 4), (3.83, 3))
            point = classify_operating_point(logistic(), [r]; initial_point=[0.3])
            @test (point.period, point.status, point.reran) == (period, :periodic, false)
            @test point.multiplier < 1
        end
        @test classify_operating_point(logistic(), [2.8]; initial_point=[0.3]).multiplier ≈ 0.8 atol = 1e-8
        chaotic = classify_operating_point(logistic(), [4.0]; initial_point=[0.3])
        @test (chaotic.period, chaotic.status) == (0, :aperiodic_or_high_period)
        @test classify_operating_point(logistic(), [5.0]; initial_point=[0.3]).status === :diverged
        @test chaotic.final_state isa Vector{Float64}
        @test_throws ArgumentError classify_operating_point(logistic(), [3.2]; initial_point=[0.3, 0.3])
        @test_throws ArgumentError classify_operating_point(logistic(), [3.2])
    end

    @testset "a closure on an unstable orbit is not a period" begin
        r = 3.9
        near_fixed_point = [1 - 1 / r + 1e-9]
        short = (iterations=34, max_period=32)
        accepted = classify_operating_point(logistic(), [r],
            OperatingPointConfig(; short..., confirmation=:none); initial_point=near_fixed_point)
        @test accepted.period == 1
        rejected = classify_operating_point(logistic(), [r],
            OperatingPointConfig(; short...); initial_point=near_fixed_point)
        @test (rejected.period, rejected.reran) == (0, true)
        unconfirmed = classify_operating_point(logistic(), [r],
            OperatingPointConfig(; short..., rerun_iterations=35); initial_point=near_fixed_point)
        @test (unconfirmed.period, unconfirmed.closure_period) == (0, 1)
        @test unconfirmed.status === :aperiodic_or_high_period
        @test isnan(unconfirmed.multiplier)
        rerun = classify_operating_point(logistic(), [r],
            OperatingPointConfig(; short..., confirmation=:rerun); initial_point=near_fixed_point)
        @test (rerun.period, rerun.reran) == (0, true)
        above = classify_operating_point(logistic(), [r],
            OperatingPointConfig(; short..., confirmation=:rerun, rerun_above=1); initial_point=near_fixed_point)
        @test (above.period, above.reran) == (1, false)
    end

    @testset "a stable closure without a periodic orbit nearby" begin
        # Chaotic, but the derivative over 16 steps is 0.44 where the orbit nearly closes.
        @test classify_operating_point(logistic(), [3.961235062160354]; initial_point=[0.3]).period == 0
        below_window = 1 + sqrt(8) - 1e-6
        @test all(x -> classify_operating_point(logistic(), [below_window]; initial_point=[x]).period == 0,
            0.05:0.1:0.95)
    end

    @testset "both sides of a period doubling" begin
        @test all(r -> classify_operating_point(logistic(), [r]; initial_point=[0.3]).period == 1,
            2.99:0.0005:2.9995)
        # The two states of the period-two orbit differ by 0.007 here, so the detector sees period one.
        # Consecutive run lengths end on opposite states.
        for iterations in (200_000, 200_001)
            point = classify_operating_point(logistic(), [3.0001],
                OperatingPointConfig(precision=1e-2, iterations=iterations); initial_point=[0.3])
            @test (point.closure_period, point.period) == (1, 2)
        end
    end

    @testset "maps without derivatives" begin
        rigid = DiscreteMap((x, p) -> SVector{1, Float64}(Float64(p[1] * x[1] * (1 - x[1]))), 1, [:r], "Rigid")
        @test_throws ArgumentError classify_operating_point(rigid, [3.2]; initial_point=[0.3])
        @test classify_operating_point(rigid, [3.2], OperatingPointConfig(confirmation=:rerun);
            initial_point=[0.3]).period == 2
    end

    radial(condition=(u, t, integrator) -> u[2]; default_initial_state=[1.0, 0.1], kwargs...) = ContinuousODE(
        (du, u, p, t) -> (r2 = u[1]^2 + u[2]^2; du[1] = u[2] + u[1] * (p[1] - r2);
                          du[2] = -u[1] + u[2] * (p[1] - r2); nothing),
        2, PoincareSection(condition; direction=:up, projection=[1], template=[0.0, 0.0], kwargs...),
        [:μ], "Radial"; tspan_hint=8.0, default_initial_state=default_initial_state, default_params=[0.25])

    @testset "continuous systems" begin
        short = OperatingPointConfig(iterations=60)
        for sys in (radial(), radial(constant_normal=[0.0, 1.0]))
            point = classify_operating_point(sys, [0.25], short)
            @test (point.period, point.status) == (1, :periodic)
            # Radial contraction over one turn: exp(-2μ * 2π).
            @test point.multiplier ≈ exp(-4pi * 0.25) rtol = 1e-3
        end
        @test classify_operating_point(radial(), [-0.001], OperatingPointConfig(iterations=1000)).status ===
            :steady_state
        @test classify_operating_point(radial(), [-1.0], short).status === :insufficient_crossings

        oblique = radial((u, t, integrator) -> u[1] + u[2])
        @test_throws ArgumentError classify_operating_point(oblique, [0.25], short)
        @test classify_operating_point(oblique, [0.25],
            OperatingPointConfig(iterations=60, confirmation=:rerun)).period == 1
    end

    @testset "circuit with returns of a few microseconds" begin
        colpitts = colpitts_simple_oscillator()
        in_microseconds = ContinuousODE((du, u, p, t) -> (colpitts.f(du, u, p, t); du .*= 1e-6; nothing), 3,
            colpitts.section, colpitts.param_names, "Colpitts in microseconds"; tspan_hint=20.0,
            default_initial_state=colpitts.default_initial_state)
        points = [classify_operating_point(sys, [20e-9, 40e-9, 265.0, 5.0, 5.0]) for sys in (colpitts, in_microseconds)]
        @test [point.period for point in points] == [8, 8]
        @test points[1].multiplier ≈ points[2].multiplier rtol = 1e-4
    end

    planar(f!, condition; dim=2, default_initial_state, tspan_hint=8.0, projection=[1], kwargs...) =
        ContinuousODE(f!, dim, PoincareSection(condition; direction=:up, projection=projection,
            template=zeros(dim), kwargs...), [:q], "Planar"; tspan_hint=tspan_hint,
            default_initial_state=default_initial_state, default_params=[0.0])
    rules = (:stability, :rerun, :none)
    regime(sys, rule; params=[0.0], iterations=200) = classify_operating_point(sys, params,
        OperatingPointConfig(iterations=iterations, confirmation=rule))

    @testset "right-hand side with a Float64 work buffer" begin
        buffer = zeros(2)
        for section in ((), (constant_normal=[0.0, 1.0],))
            sys = planar((u, t, integrator) -> u[2]; default_initial_state=[1.0, 0.1], section...) do du, u, p, t
                buffer .= u .* (0.25 - u[1]^2 - u[2]^2)
                du[1] = u[2] + buffer[1]
                du[2] = -u[1] + buffer[2]
                nothing
            end
            @test all(rule -> regime(sys, rule).period == 1, rules)
        end
    end

    @testset "stable cycle around a stable equilibrium" begin
        for (offset, radius) in ((0.0, 0.008), (100.0, 0.5), (10.0, 0.05))
            sys = planar((u, t, integrator) -> u[2]; default_initial_state=[offset + 0.9radius, 0.0],
                         constant_normal=[0.0, 1.0]) do du, u, p, t
                x, y = u[1] - offset, u[2]
                r2 = (x^2 + y^2) / radius^2
                growth = -0.2 * (r2 - 1) * (r2 - 0.25)
                du[1] = y + x * growth
                du[2] = -x + y * growth
                nothing
            end
            @test all(rule -> regime(sys, rule).status === :periodic, rules)
        end
    end

    @testset "driven systems" begin
        forced = planar((du, u, p, t) -> (du[1] = u[2]; du[2] = -u[1] - 0.2u[2] + cos(1.3t); nothing),
            (u, t, integrator) -> u[2]; default_initial_state=[1.0, 0.0], tspan_hint=2pi / 1.3)
        square_wave = planar((du, u, p, t) -> (du[1] = ((mod(t, 1) < 0.5) - u[1]) / 0.05; nothing),
            (u, t, integrator) -> -sin(2pi * t); dim=1, default_initial_state=[0.3], tspan_hint=1.0)
        for sys in (forced, square_wave)
            @test_throws ArgumentError regime(sys, :stability)
            @test regime(sys, :rerun).period == regime(sys, :none).period == 1
        end
    end

    @testset "right-hand side with a jump" begin
        damping = 0.05
        relay = ContinuousODE(
            (du, u, p, t) -> (du[1] = u[2]; du[2] = -u[1] - 2damping * u[2] + sign(u[2]); nothing),
            2, PoincareSection((u, t, integrator) -> u[1]; direction=:up, projection=[2], template=[0.0, 0.0],
                constant_normal=[1.0, 0.0]), [:q], "Relay";
            tspan_hint=8.0, default_initial_state=[0.0, 9.0], default_params=[0.0],
            switching_events=[SwitchingEvent("velocity reversal", (x, p) -> x[2])])
        point = regime(relay, :stability; iterations=300)
        @test point.period == 1
        # Between two reversals the motion is a damped half turn about a fixed centre.
        @test point.multiplier ≈ exp(-2pi * damping / sqrt(1 - damping^2)) rtol = 1e-3
    end

    @testset "errors in the system function" begin
        section = PoincareSection((u, t, integrator) -> u[1] - 0.5; direction=:up, projection=[1], template=[0.0])
        ode(f) = ContinuousODE((du, u, p, t) -> (du[1] = f(u[1]); nothing), 1, section, [:a], "Scalar";
            default_initial_state=[1.0], default_params=[0.0])
        @test_throws UndefVarError classify_operating_point(ode(x -> undefined_function(x)), [0.0])
        @test classify_operating_point(ode(x -> -1 - sqrt(x)), [0.0]).status === :integration_failed
        # The gradient of this section vanishes on it, as at an orbit tangent to the section.
        tangent = classify_operating_point(radial((u, t, integrator) -> u[2]^3; constant_normal=[0.0, 1.0]),
            [0.25], OperatingPointConfig(iterations=60))
        @test (tangent.closure_period, tangent.period) == (1, 0)
        root = DiscreteMap((x, p) -> SVector(sqrt(p[1] - x[1]^2)), 1, [:r], "Root")
        result = component_monte_carlo(v -> (root, [v.r]), [(r=1.0,), (r=-1.0,)]; initial_points=from(0.3))
        @test accepted_fraction(_ -> true, result).failed == [2]
    end

    @testset "settings are validated" begin
        @test_throws AssertionError OperatingPointConfig(confirmation=:maybe)
        @test_throws AssertionError OperatingPointConfig(iterations=32, max_period=32)
        @test_throws ArgumentError CircuitPart(:R, 100.0, 5)
        @test_throws ArgumentError CircuitPart(:R, 100.0, -0.1)
        @test_throws ArgumentError CircuitPart(:R, 100.0, 0.05; distribution=:triangular)
        @test_throws ArgumentError CircuitPart(:R, 100.0, 0.05; excluded=0.06)
        @test_throws ArgumentError CircuitPart(:R, 100.0, 0.05; lot_tolerance=0.01)
        @test_throws ArgumentError CircuitPart(:Is, -1e-9, 2.0; distribution=:loguniform)
        build(v) = (logistic(), [v.r])
        @test_throws ArgumentError component_monte_carlo(build, [CircuitPart(:r, 3.0, 0.1), CircuitPart(:r, 3.0, 0.1)])
        @test_throws ArgumentError component_monte_carlo(build, CircuitPart[])
        @test_throws ArgumentError component_monte_carlo(build, [CircuitPart(:r, 3.0, 0.1)]; n=10, circuits_per_lot=3)
        @test_throws ArgumentError component_monte_carlo(build, [CircuitPart(:r, 3.0, 0.1)]; seed=-1)
        @test_throws ArgumentError component_monte_carlo(build, [(r=3.0,), (r=NaN,)]; initial_points=from(0.3))
        @test_throws ArgumentError component_monte_carlo(v -> (logistic(), [v.r / 0]), [(r=3.0,)];
            initial_points=from(0.3))
        @test_throws ArgumentError component_monte_carlo(build, [(r=3.0,), (r=3.1,)]; circuits_per_lot=3)
        @test_throws MethodError component_monte_carlo(build, [(r=3.0,)]; parts=CircuitPart[])
        @test_throws ArgumentError component_monte_carlo(build, [CircuitPart(:r, 3.0, 0.1)])
    end

    draws(part; n=20_000, seed=UInt64(3), per_lot=1) =
        [DynamicsKit._draw_part(part, seed, i, per_lot) for i in 1:n]

    @testset "part distributions" begin
        uniform = draws(CircuitPart(:R, 100.0, 0.05))
        @test all(95 .<= uniform .<= 105)
        @test std(uniform) ≈ 5 / sqrt(3) rtol = 0.02
        gaussian = draws(CircuitPart(:R, 100.0, 0.05; distribution=:gaussian))
        @test all(95 .<= gaussian .<= 105)
        density, inside = exp(-2) / sqrt(2pi), 0.954499736103642
        @test std(gaussian) ≈ 2.5 * sqrt(1 - 4density / inside) rtol = 0.02
        sorted = draws(CircuitPart(:R, 100.0, 0.05; excluded=0.01))
        @test all(1 .<= abs.(sorted .- 100) .<= 5)
        @test mean(sorted .> 100) ≈ 0.5 atol = 0.02
        factor = draws(CircuitPart(:Is, 4e-9, 2.0; distribution=:loguniform))
        @test 4e-9 / 3 <= minimum(factor) && maximum(factor) <= 12e-9
        @test mean(log.(factor ./ 4e-9)) ≈ 0 atol = 0.02
        @test all(==(100.0), draws(CircuitPart(:R, 100.0, 0.0); n=10))
    end

    @testset "lots" begin
        first_part = draws(CircuitPart(:C1, 1.0, 0.01; lot=:C, lot_tolerance=0.03))
        second_part = draws(CircuitPart(:C2, 1.0, 0.01; lot=:C, lot_tolerance=0.03))
        @test cor(first_part, second_part) ≈ 0.9 atol = 0.01
        @test abs(cor(draws(CircuitPart(:C1, 1.0, 0.04)), draws(CircuitPart(:C2, 1.0, 0.04)))) < 0.03
        shared = draws(CircuitPart(:C1, 1.0, 0.0; lot=:C, lot_tolerance=0.03); n=100, per_lot=10)
        @test length(unique(shared)) == 10
        spread = draws(CircuitPart(:Is, 4e-9, 2.0; distribution=:loguniform, lot=:d, lot_tolerance=0.5))
        @test 4e-9 / 3 * 0.5 <= minimum(spread) && maximum(spread) <= 12e-9 * 1.5
    end

    @testset "draws are reproducible" begin
        @test DynamicsKit._part_uniform(UInt64(1), :C1, 1) === 0.481059748719903
        @test DynamicsKit._part_uniform(UInt64(1), :C2, 7) === 0.38848409959430297
        build(v) = (logistic(), [v.r])
        one = component_monte_carlo(build, [CircuitPart(:r, 3.0, 0.1)]; n=50, initial_points=from(0.3))
        two = component_monte_carlo(build, [CircuitPart(:unused, 1.0, 0.1), CircuitPart(:r, 3.0, 0.1)];
            n=50, initial_points=from(0.3), threaded=false)
        @test one.values[:, 1] == two.values[:, 2]
        @test same_outcomes(one, two)
        other_seed = component_monte_carlo(build, [CircuitPart(:r, 3.0, 0.1)]; n=50, seed=2, initial_points=from(0.3))
        @test one.values != other_seed.values
        stored = component_monte_carlo(build, [part_values(one, i) for i in 1:50]; initial_points=from(0.3))
        @test same_outcomes(stored, one)
        @test isempty(stored.parts)

        lots = [CircuitPart(:r, 3.0, 0.01; lot=:reel, lot_tolerance=0.1)]
        drawn = component_monte_carlo(build, lots; n=100, circuits_per_lot=10, initial_points=from(0.3))
        again = component_monte_carlo(build, [part_values(drawn, i) for i in 1:100];
            circuits_per_lot=10, initial_points=from(0.3))
        @test accepted_fraction(resolved_as(1), again) == accepted_fraction(resolved_as(1), drawn)
        yield = accepted_fraction(resolved_as(1), drawn)
        @test length(yield.lot_fractions) == 10
        @test yield.upper ≈ DynamicsKit._binomial_upper(10 * yield.fraction, 10, 0.025)
    end

    @testset "each circuit starts from its own default state" begin
        build(v) = (radial(default_initial_state=[v.x, 0.0]), [0.25])
        result = component_monte_carlo(build, [(x=1.0,), (x=0.0,)], OperatingPointConfig(iterations=60))
        @test [point.period for point in result.outcomes[:, 1]] == [1, 0]
        @test isempty(result.initial_points)
    end

    @testset "accepted fraction of a map with a known window" begin
        result = component_monte_carlo(v -> (logistic(), [v.r]), [CircuitPart(:r, 3.0, 0.1)];
            n=2000, initial_points=from(0.3))
        r = result.values[:, 1]
        periods = [point.period for point in result.outcomes[:, 1]]
        away = abs.(r .- 3) .> 0.005
        @test all(periods[away] .== ifelse.(r[away] .< 3, 1, 2))
        period_one = accepted_fraction(resolved_as(1), result)
        @test period_one.lower < 0.5 < period_one.upper
        @test period_one.accepted + accepted_fraction(resolved_as(2), result).accepted == 2000
        @test isempty(period_one.failed) && isempty(period_one.unconfirmed)
        @test accepted_fraction(resolved_as(1), result; confidence=0.8).upper < period_one.upper
    end

    @testset "diverged circuits are always rejected" begin
        build(v) = (logistic(), [v.r])
        result = component_monte_carlo(build, [(r=2.8,), (r=5.0,), (r=3.2,)]; initial_points=from(0.3))
        every = accepted_fraction(_ -> true, result)
        @test (every.accepted, every.failed) == (2, [2])
        either = component_monte_carlo(build, [(r=2.8,)]; initial_points=[[0.3], [2.0]])
        @test size(either.outcomes) == (1, 2)
        @test accepted_fraction(resolved_as(1), either).accepted == 0
    end

    @testset "binomial interval" begin
        lower, upper = DynamicsKit._binomial_lower, DynamicsKit._binomial_upper
        @test lower(0, 10, 0.025) == 0.0
        @test upper(0, 10, 0.025) ≈ 1 - 0.025^(1 / 10)
        @test upper(10, 10, 0.025) == 1.0
        tail(p, ks) = sum(binomial(20, k) * p^k * (1 - p)^(20 - k) for k in ks)
        @test tail(upper(4, 20, 0.025), 0:4) ≈ 0.025
        @test tail(lower(4, 20, 0.025), 4:20) ≈ 0.025
    end

    @testset "boost converter in its chaotic band" begin
        parts = [CircuitPart(:L, 1.5e-3, 0.10), CircuitPart(:C, 10e-6, 0.20), CircuitPart(:T, 50e-6, 0.01),
                 CircuitPart(:Iref, 1.0, 0.01), CircuitPart(:E, 6.4, 0.15), CircuitPart(:R, 40.0, 0.10)]
        build(v) = (boost_converter(L=v.L, C=v.C, T=v.T), [v.Iref, v.E, v.R, 0.0])
        run(config) = component_monte_carlo(build, parts, config; n=1000, initial_points=[[9.6, 0.8]])
        periodic(result) = accepted_fraction(point -> point.period > 0, result).accepted
        @test periodic(run(OperatingPointConfig(confirmation=:none))) > 0
        @test periodic(run(OperatingPointConfig())) == 0
    end

    @testset "Vilnius circuits with stored periods" begin
        stored = [
            (0.360916, 0.212328, 8), (0.360849, 0.210313, 4), (0.366346, 0.202228, 4),
            (0.365703, 0.211406, 16), (0.366437, 0.202894, 12),
            (0.361435, 0.196981, 0), (0.362961, 0.199633, 0),
        ]
        for config in (OperatingPointConfig(), OperatingPointConfig(confirmation=:rerun, rerun_above=8))
            result = component_monte_carlo(v -> (vilnius_oscillator(), [v.a, 30.0, v.eps]),
                [(a=a, eps=eps) for (a, eps, _) in stored], config)
            @test [point.period for point in result.outcomes[:, 1]] == [period for (_, _, period) in stored]
        end
        loose = classify_operating_point(vilnius_oscillator(), [0.365703, 30.0, 0.211406],
            OperatingPointConfig(rerun_tolerance=1e-6))
        @test loose.period == 16
    end

    @testset "serialization" begin
        parts = [CircuitPart(:r, 3.2, 0.2; lot=:reel, lot_tolerance=0.01), CircuitPart(:x, 1.0, 0.05; excluded=0.01)]
        result = component_monte_carlo(v -> (logistic(), [v.r]), parts; n=12, circuits_per_lot=3,
            initial_points=[[0.3], [0.6]], label="example")
        plain = serialize_component_monte_carlo_result(result)
        # What a JSON reader returns: untyped arrays, and whole numbers as integers.
        as_json(x::AbstractDict) = Dict{String, Any}(key => as_json(value) for (key, value) in x)
        as_json(x::AbstractVector) = Any[as_json(value) for value in x]
        as_json(x::Float64) = isinteger(x) ? Int(x) : x
        as_json(x) = x
        for data in (plain, as_json(plain))
            restored = deserialize_component_monte_carlo_result(data)
            for name in fieldnames(ComponentMonteCarloResult)
                name === :outcomes && continue
                @test isequal(getfield(restored, name), getfield(result, name))
            end
            @test same_outcomes(restored, result)
        end
        shortened = merge(plain, Dict("parameters" => plain["parameters"][1:6]))
        @test_throws ErrorException deserialize_component_monte_carlo_result(shortened)
        one_status = merge(plain, Dict("outcomes" => merge(plain["outcomes"],
            Dict("status" => plain["outcomes"]["status"][1:1]))))
        @test_throws ErrorException deserialize_component_monte_carlo_result(one_status)
        @test_throws ErrorException deserialize_component_monte_carlo_result(
            merge(plain, Dict("format" => "component-monte-carlo-v0")))
    end
end
