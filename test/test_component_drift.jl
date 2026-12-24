@testset "Component drift" begin
    # Period one while p[1] < 0, period two otherwise.
    switch = DiscreteMap((x, p) -> SVector(p[1] < 0 ? 0.5 * x[1] : -1.5 * x[1] + 0.5 * x[1]^3), 1, [:gap], "Switch")
    start = (initial_points=[[0.3]],)
    fixed(point) = point.period == 1
    in_band(margin) = (v, condition) -> (switch, [abs(condition) - margin(v)])
    margins = [CircuitPart(:margin, 1.0, 0.9)]
    fails_beyond_margin = in_band(v -> v.margin)
    drift(build, circuits, conditions; options...) =
        component_drift(build, circuits, conditions; accept=fixed, start..., options...)

    @testset "first failures of a linear drift" begin
        result = drift(fails_beyond_margin, margins, -1.5:0.5:1; reference=0, n=1000)
        margin = result.at_reference.values[:, 1]
        fraction = surviving_fraction(result)
        # The margins are uniform between 0.1 and 1.9, and every circuit fails exactly beyond its margin.
        exact(condition) = clamp((1.9 - abs(condition)) / 1.8, 0, 1)
        for (condition, survived) in zip(result.conditions, fraction.by_condition)
            @test survived == count(>(abs(condition)), margin) / 1000
            @test survived ≈ exact(condition) atol = 0.05
        end
        @test fraction.circuits == 1000
        unsorted = drift(fails_beyond_margin, [(margin=0.7,)], [1, 0, 0.5, 0]; reference=0, max_halvings=0)
        @test unsorted.conditions == [0, 0.5, 1]
        @test only(first_failures(unsorted)).last_accepted == 0.5
        @test fraction.lower < exact(1.5) < fraction.upper
        failures = first_failures(result)
        @test all(f -> abs(f.last_accepted) < margin[f.circuit] <= abs(f.first_rejected), failures)
        @test all(f -> f.last_accepted * f.first_rejected >= 0, failures)
        @test count(f -> f.first_rejected > 0, failures) == count(<=(1), margin)
        @test count(f -> f.first_rejected < 0, failures) == count(<=(1.5), margin)
        @test all(f -> f.from_initial && f.from_previous, failures)
    end

    @testset "circuits rejected at the reference are not followed" begin
        result = drift((v, condition) -> (switch, [condition - v.margin]), [(margin=0.5,), (margin=2.0,)], [1, 1.5])
        @test accepted_fraction(fixed, result.at_reference).accepted == 1
        @test all(ismissing, result.outcomes[1, 2, :])
        fraction = surviving_fraction(result)
        @test (fraction.survived, fraction.circuits) == (1, 1)
        nothing_accepted = drift((v, condition) -> (switch, [1.0]), [(margin=1.0,)], [0, 1])
        fraction = surviving_fraction(nothing_accepted)
        @test (fraction.circuits, fraction.lower, fraction.upper) == (0, 0.0, 1.0)
        @test isnan(fraction.fraction)
        @test isempty(first_failures(nothing_accepted))
    end

    @testset "halving finds a window between two conditions" begin
        # Circuits fail only between 0.45 and 0.55; the steps of 1 miss this window.
        window = (v, condition) -> (switch, [0.05 - abs(condition - 0.5)])
        circuits = [(x=Float64(k),) for k in 1:20]
        @test surviving_fraction(drift(window, circuits, 0:1; max_halvings=0)).fraction == 1
        found = drift(window, circuits, 0:1)
        @test surviving_fraction(found).fraction == 0
        @test found.refinement == [(conditions=2, survived=20), (conditions=3, survived=0)]
        @test found.conditions == [0, 0.5, 1]
        @test first(first_failures(found)).first_rejected == 0.5
    end

    @testset "halving stops when the change is below half the interval width" begin
        # The first k of the 100 circuits accepted at the reference fail in a window that the first halving finds.
        # Half the width of the 95 % interval is 0.044 for 96 survivors and 0.048 for 95, so the halving stops
        # for k = 4 and continues for k = 5.
        window(v, condition) = (switch, [v.rejected == 1 ? 1.0 : v.window == 1 ? 0.05 - abs(condition - 0.5) : -1.0])
        circuits(k) = [(rejected=i > 100, window=i <= k) for i in 1:200]
        passes(k) = length(drift(window, circuits(k), 0:1).refinement)
        @test passes(4) == 2
        @test passes(5) == 3
        settled = drift(fails_beyond_margin, margins, 0:1; n=200)
        @test length(settled.refinement) == 2
        # A third of the circuits fail in each of the windows at 1/2, 1/4 and 1/8.
        nested = (v, condition) -> (switch, [0.01 - abs(condition - v.window)])
        circuits = [(window=w,) for w in repeat([0.5, 0.25, 0.125], 40)]
        @test [step.survived for step in drift(nested, circuits, 0:1).refinement] == [120, 80, 40, 0]
        @test [step.survived for step in drift(nested, circuits, 0:1; max_halvings=2).refinement] == [120, 80, 40]
    end

    @testset "conditions already simulated are kept" begin
        coarse = drift(fails_beyond_margin, margins, 0:1; n=50, max_halvings=0)
        fine = drift(fails_beyond_margin, margins, 0:1; n=50, max_halvings=1)
        @test isequal(coarse.accepted[:, :, 1], fine.accepted[:, 1:2:end, 1])
        # Two starts at each of three conditions, and the carried-over start at 1 again after the halving.
        simulated = Ref(0)
        component_drift(fails_beyond_margin, [(margin=5.0,)], 0:1; accept=_ -> (simulated[] += 1; true), start...,
            max_halvings=1, threaded=false)
        @test simulated[] == 7
    end

    # Two stable states, x > 0 and x < 0. The upper one disappears below p[1] = -0.385.
    bistable = DiscreteMap((x, p) -> SVector(x[1] + 0.2 * (p[1] + x[1] - x[1]^3)), 1, [:bias], "Bistable")
    upper(point) = point.final_state[1] > 0
    bias(v, condition) = (bistable, [condition])
    hysteresis(x; options...) = component_drift(bias, [(x=1.0,)], [-0.5, -0.3, -0.2, 0]; reference=0, accept=upper,
        initial_points=[[x]], max_halvings=0, options...)

    @testset "start from rest and from the previous state" begin
        failure = only(first_failures(hysteresis(0.15)))
        @test (failure.last_accepted, failure.first_rejected) == (0, -0.2)
        @test (failure.from_initial, failure.from_previous) == (true, false)
        @test size(hysteresis(0.15).outcomes, 3) == 2
        both = only(first_failures(hysteresis(0.95)))
        @test (both.first_rejected, both.from_initial, both.from_previous) == (-0.5, true, true)
        rest_only = hysteresis(0.15; follow=false)
        @test size(rest_only.outcomes, 3) == 1
        @test only(first_failures(rest_only)).from_previous == false
        several = component_drift(bias, [(x=1.0,)], [-0.2, 0]; reference=0, accept=upper,
            initial_points=[[0.95], [0.15]], max_halvings=0)
        @test isequal(several.accepted[1, 1, :], [true, false, true, true])
        @test only(first_failures(several)).from_initial
        one_rejected = component_drift(bias, [(x=1.0,)], [-0.2, 0]; accept=upper,
            initial_points=[[0.95], [0.15]], max_halvings=0)
        @test surviving_fraction(one_rejected).circuits == 0
    end

    @testset "every initial state is carried over" begin
        result = component_drift(bias, [(x=1.0,)], [0, -0.2, -0.3]; reference=0, accept=_ -> true,
            initial_points=[[0.95], [-0.95]], max_halvings=0)
        @test sign.([point.final_state[1] for point in result.outcomes[1, 1, :]]) == [1, -1, 1, -1]
        from_saddle = component_drift(bias, [(x=1.0,)], [0, -0.1, -0.2]; reference=0, accept=_ -> true,
            initial_points=[[0.15]], max_halvings=0)
        @test from_saddle.outcomes[1, 1, 1].final_state[1] < 0 < from_saddle.outcomes[1, 1, 2].final_state[1]
    end

    @testset "halved steps give the result of the fine steps" begin
        # The upper state vanishes only near condition 0.5, so a circuit left running is in the lower one at 1.
        vanishing(v, condition) = (bistable, [abs(condition - 0.5) < 0.1 ? -0.5 : 0.0])
        not_lower(point) = !(abs(point.final_state[1] + 1) < 0.05)
        run(conditions, halvings) = component_drift(vanishing, [(x=1.0,)], conditions; accept=not_lower,
            initial_points=[[0.95]], max_halvings=halvings)
        halved, direct = run(0:1, 1), run(0:0.5:1, 0)
        @test isequal(halved.accepted, direct.accepted)
        @test first_failures(halved) == first_failures(direct)
        @test only(first_failures(halved)).first_rejected == 1
    end

    # The upper of two states moves with the condition. A step of 1 leaves a carried-over state in the lower one.
    tracking = DiscreteMap((x, p) -> (y = x[1] - 3p[1]; SVector(3p[1] + y + 0.2 * (1.2 * tanh(3y) - y), p[1])), 2,
        [:shift], "Tracking")
    in_upper(point) = point.final_state[1] > 3 * point.final_state[2]
    track(circuits, conditions; options...) = component_drift((v, condition) -> (tracking, [v.k * condition]),
        circuits, conditions; accept=in_upper, initial_points=[[20.0, 0.0]], options...)

    @testset "halving continues while large steps reject circuits" begin
        circuits = [(k=i <= 39 ? 1.0 : 0.1,) for i in 1:40]
        @test surviving_fraction(track(circuits, 0:0.25:1; max_halvings=0)).survived == 40
        coarse = track(circuits, 0:1; max_halvings=0)
        @test surviving_fraction(coarse).survived == 1
        @test all(f -> f.from_previous && !f.from_initial, first_failures(coarse))
        @test surviving_fraction(track(circuits, 0:1)).survived == 40
        @test surviving_fraction(track(circuits[1:1], 0:1)).survived == 1
    end

    @testset "a carried-over state leaves an orbit that has become unstable" begin
        result = component_drift((v, condition) -> (switch, [condition - 0.5]), [(x=1.0,)], 0:1;
            accept=point -> point.period in (1, 2), start..., max_halvings=0)
        @test [point.period for point in result.outcomes[1, 2, :]] == [2, 2]
        cells = DiscreteMap((x, p) -> SVector(x[1] + 0.2 * (p[1] * x[1] - x[1] * x[2]^2),
            x[2] + 0.2 * (p[1] * x[2] - x[2] * x[1]^2)), 2, [:gain], "Cells")
        states = component_drift((v, condition) -> (cells, [1 + condition]), [(x=1.0,)], [0, 0.1];
            accept=_ -> true, initial_points=[[1.0, 1.0]], max_halvings=0).outcomes[1, 2, 2].final_state
        @test !(states[1] ≈ states[2])
    end

    @testset "circuits are built only up to their first failure" begin
        build(v, condition) = condition > 1 ? error("not reached") : (switch, [condition - 0.5])
        @test only(first_failures(drift(build, [(x=1.0,)], 0:2; max_halvings=0))).first_rejected == 1
    end

    @testset "the state is carried over from the previous condition" begin
        # The upper state vanishes at condition 1 (bias -0.5), so a circuit left running is still in the lower one
        # at condition 2.
        returned = component_drift((v, condition) -> (bistable, [condition < 1 ? 0.0 : condition < 2 ? -0.5 : 0.0]),
            [(x=1.0,)], [0, 1, 2]; accept=_ -> true, initial_points=[[0.95]], max_halvings=0)
        @test returned.outcomes[1, 3, 1].final_state[1] ≈ 1
        @test returned.outcomes[1, 3, 2].final_state[1] ≈ -1
    end

    @testset "a diverging map is rejected" begin
        blow_up = DiscreteMap((x, p) -> SVector(p[1] * x[1]), 1, [:gain], "Growth")
        result = component_drift((v, condition) -> (blow_up, [condition]), [(x=1.0,)], [0.5, 2.0];
            accept=_ -> true, initial_points=[[0.3]], max_halvings=0)
        @test only(first_failures(result)).first_rejected == 2
    end

    @testset "continuous systems" begin
        radial = ContinuousODE(
            (du, u, p, t) -> (r2 = u[1]^2 + u[2]^2; du[1] = u[2] + u[1] * (p[1] - r2);
                              du[2] = -u[1] + u[2] * (p[1] - r2); nothing),
            2, PoincareSection((u, t, integrator) -> u[2]; direction=:up, projection=[1], template=[0.0, 0.0],
                constant_normal=[0.0, 1.0]), [:μ], "Radial"; tspan_hint=8.0, default_initial_state=[1.0, 0.1],
            default_params=[0.25])
        config = OperatingPointConfig(iterations=60)
        result = component_drift((v, condition) -> (radial, [v.gain - condition]), [(gain=0.25,), (gain=0.5,)],
            [0, 0.2, 0.4], config; accept=fixed, max_halvings=0)
        @test isequal(result.accepted[:, :, 1], result.accepted[:, :, 2])
        @test [f.circuit for f in first_failures(result)] == [1]
        @test result.outcomes[2, 3, 2].multiplier ≈ exp(-4pi * 0.1) rtol = 1e-3

        forced = ContinuousODE((du, u, p, t) -> (du[1] = u[2]; du[2] = -u[1] - 0.2u[2] + cos(1.3t); nothing), 2,
            PoincareSection((u, t, integrator) -> u[2]; direction=:up, projection=[1], template=[0.0, 0.0]),
            [:q], "Forced"; tspan_hint=2pi / 1.3, default_initial_state=[1.0, 0.0], default_params=[0.0])
        rerun = OperatingPointConfig(iterations=200, confirmation=:rerun)
        follow(value) = component_drift((v, condition) -> (forced, [condition]), [(x=1.0,)], [0, 1], rerun;
            accept=fixed, follow=value, max_halvings=0)
        @test_throws ArgumentError follow(true)
        @test surviving_fraction(follow(false)).fraction == 1
        @test_throws ArgumentError component_drift((v, condition) -> (forced, [condition]), [(x=1.0,)], [0, 1],
            rerun; accept=_ -> false)

        tolerances = (reltol=1e-3, abstol=1e-3)
        loose = component_drift((v, condition) -> (radial, [0.25 + condition]), [(x=1.0,)], [0, 0.2], config;
            accept=fixed, max_halvings=0, label="loose", tolerances...)
        @test loose.outcomes[1, 2, 1].final_state ==
            classify_operating_point(radial, [0.45], config; tolerances...).final_state
        @test loose.at_reference.label == "loose"

        # The drive is zero at the default state, so time dependence must be tested at other states too.
        driven = ContinuousODE((du, u, p, t) -> (du[1] = u[2]; du[2] = -u[1] - 0.1u[2] + p[1] * u[1] * cos(2t);
            nothing), 2, forced.section, [:q], "Parametric"; tspan_hint=Float64(pi), default_initial_state=[0.0, 1.0],
            default_params=[0.1])
        @test_throws ArgumentError component_drift((v, condition) -> (driven, [0.1 + condition]), [(x=1.0,)], [0, 1],
            rerun; accept=_ -> true)
        # The square root leaves its domain at the last condition.
        root = ContinuousODE((du, u, p, t) -> radial.f(du, u, [sqrt(p[1])], t), 2, radial.section, [:μ], "Root";
            tspan_hint=8.0, default_initial_state=[1.0, 0.1], default_params=[0.25])
        failed = component_drift((v, condition) -> (root, [0.25 - condition]), [(x=1.0,)], [0, 0.2, 0.4], config;
            accept=fixed, max_halvings=0)
        @test failed.outcomes[1, 3, 1].status === :integration_failed
        @test only(first_failures(failed)).first_rejected == 0.4
    end

    @testset "threads, seeds and part influence" begin
        parts = [CircuitPart(:margin, 1.0, 0.9), CircuitPart(:unused, 1.0, 0.1)]
        serial = drift(fails_beyond_margin, parts, 0:1; n=300, seed=3, threaded=false)
        parallel = drift(fails_beyond_margin, parts, 0:1; n=300, seed=3)
        @test isequal(serial.accepted, parallel.accepted)
        @test serial.at_reference.seed == 3
        ranking = part_influence(serial)
        @test first(ranking).part === :margin
        @test first(ranking).separation > 0.9
        @test last(ranking).separation < last(ranking).chance_level
        partly_accepted = drift((v, condition) -> (switch, [condition - v.margin]), parts, [0.5, 1]; n=300)
        @test surviving_fraction(partly_accepted).circuits < 300
        @test first(part_influence(partly_accepted)).separation == 1
        @test surviving_fraction(serial; confidence=0.99).lower < surviving_fraction(serial).lower
    end

    @testset "boost converter with an ageing capacitor" begin
        parts = [CircuitPart(:C, 12e-6, 0.20), CircuitPart(:Iref, 1.5, 0.10), CircuitPart(:loss, 0.125, 0.999)]
        ageing(slope) = component_drift(
            (v, life) -> (boost_converter(C=v.C * (1 - v.loss * life)), [v.Iref, 10.0, 20.0, slope]),
            parts, 0:0.5:1; accept=fixed, n=300, initial_points=[[15.0, 1.0]])
        @test 0.8 < surviving_fraction(ageing(0.0)).fraction < 0.95
        @test surviving_fraction(ageing(2000.0)).fraction == 1
    end

    @testset "settings are validated" begin
        circuits = [(margin=1.0,)]
        @test_throws ArgumentError drift(fails_beyond_margin, circuits, [0])
        @test_throws ArgumentError drift(fails_beyond_margin, circuits, [0, Inf])
        @test_throws ArgumentError drift(fails_beyond_margin, circuits, 0:1; reference=0.5)
        @test_throws ArgumentError drift(fails_beyond_margin, circuits, 0:1; max_halvings=-1)
        @test_throws ArgumentError drift(fails_beyond_margin, margins, 0:1; n=0)
        @test_throws ArgumentError drift(fails_beyond_margin, [(margin=NaN,)], 0:1)
        for points in (Vector{Float64}[], [[0.3, 0.1]])
            @test_throws ArgumentError component_drift(fails_beyond_margin, circuits, 0:1; accept=fixed,
                initial_points=points)
        end
        @test_throws ArgumentError drift((v, condition) -> (switch, [condition / 0]), circuits, 1:2)
        @test_throws MethodError drift(fails_beyond_margin, margins, 0:1; circuits_per_lot=2)
        @test_throws UndefKeywordError component_drift(fails_beyond_margin, circuits, 0:1; start...)
        @test_throws ArgumentError surviving_fraction(drift(fails_beyond_margin, circuits, 0:1); confidence=0)
    end

    @testset "serialization" begin
        result = drift(fails_beyond_margin, margins, -1:1; reference=0, n=30)
        plain = serialize_component_drift_result(result)
        as_json(x::AbstractDict) = Dict{String, Any}(key => as_json(value) for (key, value) in x)
        as_json(x::AbstractVector) = Any[as_json(value) for value in x]
        as_json(x::Float64) = isinteger(x) ? Int(x) : x
        as_json(x) = x
        for data in (plain, as_json(plain))
            restored = deserialize_component_drift_result(data)
            for name in (:conditions, :reference, :accepted, :follow, :refinement)
                @test isequal(getfield(restored, name), getfield(result, name))
            end
            @test first_failures(restored) == first_failures(result)
            @test surviving_fraction(restored) == surviving_fraction(result)
            @test part_influence(restored) == part_influence(result)
            periods(r) = [ismissing(point) ? missing : point.period for point in r.outcomes]
            @test isequal(periods(restored), periods(result))
        end
        @test_throws ErrorException deserialize_component_drift_result(
            merge(plain, Dict("accepted" => plain["accepted"][1:3])))
        @test_throws ErrorException deserialize_component_drift_result(
            merge(plain, Dict("conditions" => plain["conditions"][1:2])))
        @test_throws ErrorException deserialize_component_drift_result(merge(plain, Dict("reference" => 0.3)))
        @test_throws ErrorException deserialize_component_drift_result(Dict("format" => "component-drift-v0"))
    end
end
