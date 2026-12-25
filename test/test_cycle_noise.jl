using Statistics

@testset "Cycle noise" begin
    normal_tail(z) = (1 - DynamicsKit.erf(z / sqrt(2))) / 2
    matches(level, exact) = abs(level.rate - exact) < 3.5 * sqrt(exact / level.cycles)
    offset_noise(sigma; options...) = CycleNoise(:offset, sigma; options...)

    @testset "scatter of a linear map" begin
        linear(mu) = DiscreteMap((x, p) -> SVector(mu * x[1] + p[1]), 1, [:offset], "Linear map")
        regime(mu, noise) = cycle_noise_regime(linear(mu), [1.0], noise; initial_point=[0.0], cycles=200_000)
        sigma = 0.001
        for mu in (0.5, -0.5, 0.95, -0.95)
            independent = regime(mu, offset_noise(sigma))
            edge = regime(mu, offset_noise(sigma; kind=:edge))
            @test only(independent.scatter) ≈ sigma / sqrt(1 - mu^2) rtol = 0.03
            @test only(edge.scatter) ≈ sigma * sqrt(2 / (1 + mu)) rtol = 0.03
            for result in (independent, edge)
                @test result.regime === :periodic
                @test only(result.predicted_scatter) ≈ only(result.scatter) rtol = 1e-6
                @test result.exponent ≈ log(abs(mu))
                @test only(result.orbit) ≈ 1 / (1 - mu)
                @test result.border_margin == Inf
            end
        end
        alternating = regime(0.5, offset_noise(sigma; sequence=[1, -1]))
        @test only(alternating.scatter) ≈ sigma / 1.5
        both = regime(0.5, [offset_noise(sigma), offset_noise(sigma; sequence=[1, -1])])
        @test only(both.scatter)^2 ≈ sigma^2 / 0.75 + (sigma / 1.5)^2 rtol = 0.03
    end

    @testset "exponent of a skew tent map with a varying peak" begin
        # Every peak position leaves the uniform density invariant, so the exponent is the mean entropy.
        tent = DiscreteMap((x, p) -> SVector(x[1] < p[1] ? x[1] / p[1] : (1 - x[1]) / (1 - p[1])), 1, [:peak], "Tent")
        entropy(c) = -c * log(c) - (1 - c) * log(1 - c)
        peaks = [0.1, 0.35, 0.6]
        result = cycle_noise_regime(tent, [0.4], CycleNoise(:peak, 1.0; sequence=peaks ./ 0.4 .- 1);
            initial_point=[0.3], cycles=400_000)
        @test result.regime === :chaotic
        @test result.exponent ≈ sum(entropy, peaks) / 3 atol = 2 * result.exponent_error
        # The logarithms of the slopes are independent, so the width of the interval is known as well.
        variance(c) = c * log(c)^2 + (1 - c) * log(1 - c)^2 - entropy(c)^2
        @test result.exponent_error ≈ 2.093 * sqrt(sum(variance, peaks) / 3 / 400_000) rtol = 0.5
        @test isempty(result.orbit) && isnan(result.away_fraction)

        nodes = range(-8, 8; length=4001)
        weights = exp.(-nodes .^ 2 ./ 2)
        expected = sum(weights .* entropy.(0.4 .* (1 .+ 0.1 .* nodes))) / sum(weights)
        gaussian = cycle_noise_regime(tent, [0.4], CycleNoise(:peak, 0.1); initial_point=[0.3], cycles=400_000)
        @test gaussian.exponent ≈ expected atol = 2 * gaussian.exponent_error
    end

    # Inside the threshold the next state is the deviation of the offset alone, so every cycle escapes with the
    # same probability. Outside it the map jumps to another fixed point.
    trap(; far=10.0, events=SwitchingEvent[]) = DiscreteMap(
        (x, p) -> SVector((abs(x[1]) < 0.3 ? zero(x[1]) : oftype(x[1], far)) + (p[1] - 1)), 1, [:offset], "Trap";
        switching_events=events)

    @testset "escape rate with a known probability" begin
        sigmas = [0.08, 0.1, 0.12]
        result = escape_rate(trap(), [1.0], offset_noise(0.1); initial_point=[0.1], factors=[1.2, 0.8, 1.0],
            cycles=400_000)
        @test [level.factor for level in result.levels] == [0.8, 1.0, 1.2]
        for (level, sigma) in zip(result.levels, sigmas)
            exact = 2 * normal_tail(0.3 / sigma)
            @test level.lower < level.rate < level.upper
            @test matches(level, exact)
            @test level.rate == level.escapes / level.cycles
        end
        @test result.levels[1].cycles == 400_000
        @test result.levels[3].escapes == 1600
        @test result.levels[3].cycles < 400_000

        single = escape_rate(trap(), [1.0], offset_noise(0.1); initial_point=[0.1], factors=[0.8, 1.0, 1.2],
            cycles=400_000, threaded=false)
        @test single.levels == result.levels
        other = escape_rate(trap(), [1.0], offset_noise(0.1); initial_point=[0.1], cycles=400_000, seed=2)
        @test only(other.levels).escapes != result.levels[2].escapes

        diverging = escape_rate(trap(far=1e9), [1.0], offset_noise(0.1); initial_point=[0.1], cycles=400_000)
        @test only(diverging.levels) == result.levels[2]
    end

    @testset "limits of the rate" begin
        rate = DynamicsKit._poisson_rate
        @test rate(0, 1000, 0.95).upper ≈ -log(0.05) / 1000
        @test rate(0, 1000, 0.95).lower == 0
        # Exact limits for 10 counts (Garwood 1936).
        @test rate(10, 1, 0.95).lower ≈ 4.795 atol = 0.001
        @test rate(10, 1, 0.95).upper ≈ 18.390 atol = 0.001
    end

    @testset "loss of the orbit" begin
        result = cycle_noise_regime(trap(), [1.0], offset_noise(0.1); initial_point=[0.1])
        # The other fixed point is stable, so the orbit is lost once and never recovered.
        @test result.escapes == 1
        @test result.away_fraction > 0.95
        @test result.regime === :irregular

        diverged = cycle_noise_regime(trap(far=1e9), [1.0], offset_noise(0.1); initial_point=[0.1])
        @test diverged.regime === :diverged
        @test diverged.escapes == 1
        @test only(diverged.orbit) == 0
        @test isnan(only(diverged.scatter)) && isnan(diverged.exponent)

        # The map is not defined beyond the threshold.
        root = DiscreteMap((x, p) -> SVector(0 * sqrt(0.3 - x[1]) + (p[1] - 1)), 1, [:offset], "Root")
        outside = cycle_noise_regime(root, [1.0], offset_noise(0.1); initial_point=[0.1])
        @test (outside.regime, outside.escapes) == (:invalid_state, 1)
        rate = only(escape_rate(root, [1.0], offset_noise(0.1); initial_point=[0.1], cycles=400_000).levels)
        @test matches(rate, normal_tail(3))

        # One disturbance alone takes the state out of the permitted range.
        amplifier = DiscreteMap((x, p) -> SVector(1e9 * (p[1] - 1)), 1, [:offset], "Amplifier")
        jump = cycle_noise_regime(amplifier, [1.0], offset_noise(0.04); initial_point=[0.0])
        @test (jump.regime, jump.escapes) == (:diverged, 1)

        # The noise-free map is not followed beyond the divergence cutoff.
        whole(x) = Int(floor(DynamicsKit.ForwardDiff.value(x)))
        steps = DiscreteMap((x, p) -> SVector((abs(x[1]) < 0.3 ? zero(x[1]) : 10 * x[1] + 0 * whole(x[1])) + (p[1] - 1)),
            1, [:offset], "Steps")
        @test cycle_noise_regime(steps, [1.0], offset_noise(0.1); initial_point=[0.1]).regime === :diverged
        @test only(escape_rate(steps, [1.0], offset_noise(0.1); initial_point=[0.1], cycles=1600).levels).escapes > 0

        growing = DiscreteMap((x, p) -> SVector(2 * x[1] + p[1]), 1, [:offset], "Growing")
        @test cycle_noise_regime(growing, [1.0], offset_noise(0.1); initial_point=[0.1]).regime === :diverged

        # Period two with the values center ± width. A large offset moves the state to the other point, which
        # shifts the orbit by one cycle although the state is never far from it.
        for (center, width) in ((0.0, 1.0), (1.0, 2e-4))
            flip = DiscreteMap((x, p) -> SVector(center + width * ((x[1] > center ? -one(x[1]) : one(x[1])) +
                10 * (p[1] - 1))), 1, [:offset], "Flip")
            start = [center + width]
            slipping = cycle_noise_regime(flip, [1.0], offset_noise(0.04); initial_point=start)
            exact = normal_tail(1 / 0.4)
            @test slipping.noise_free.period == 2
            @test slipping.regime === :intermittent
            @test slipping.away_fraction == 0
            @test slipping.escapes / 100_000 ≈ exact atol = 4 * sqrt(exact / 100_000)
            slips = escape_rate(flip, [1.0], offset_noise(0.04); initial_point=start, cycles=200_000)
            @test matches(only(slips.levels), exact)
        end
    end

    @testset "excursions that keep their phase" begin
        # Period two at x = 0 and x = 1 with the basin boundary at 0.8 instead of the midpoint.
        uneven = DiscreteMap((x, p) -> SVector((x[1] > 0.8 ? zero(x[1]) : one(x[1])) + 10 * (p[1] - 1)), 1, [:offset], "Uneven")
        rate = only(escape_rate(uneven, [1.0], offset_noise(0.012); initial_point=[0.0], cycles=400_000).levels)
        exact = (normal_tail(0.8 / 0.12) + normal_tail(0.2 / 0.12)) / 2
        @test matches(rate, exact)

        # Period four, with two of its points close together.
        converter = boost_converter(clock_parameter=true)
        period_four = cycle_noise_regime(converter, [2.45, 10.0, 20.0, 0.0, 100e-6], CycleNoise(:T, 0.003);
            initial_point=[15.0, 0.8])
        @test period_four.noise_free.period == 4
        @test (period_four.regime, period_four.escapes) == (:periodic, 0)
        @test period_four.scatter ≈ period_four.predicted_scatter rtol = 0.03
    end

    @testset "a coexisting orbit very close by" begin
        # Two stable fixed points at center ± 0.4 with the boundary between them.
        pair(center) = DiscreteMap((x, p) -> SVector(center + (x[1] > center ? 0.4 : -0.4) + (p[1] - 1)), 1, [:offset], "Pair")
        for center in (0.0, 1000.0)
            rate = only(escape_rate(pair(center), [1.0], offset_noise(0.12); initial_point=[center + 0.4], cycles=400_000).levels)
            @test matches(rate, normal_tail(0.4 / 0.12))
        end
        # The same in a component much smaller than the other one.
        small = DiscreteMap((x, p) -> SVector(20 * one(x[1]), 1e-6 * ((x[2] > 0 ? 1 : -1) + 10 * (p[1] - 1))), 2,
            [:offset], "Small component")
        rate = only(escape_rate(small, [1.0], offset_noise(0.04); initial_point=[20.0, 1e-6], cycles=400_000).levels)
        @test matches(rate, normal_tail(1 / 0.4))
    end

    @testset "maps that always return to their orbit" begin
        never_escapes(sys, noise, start; cycles=16_000) =
            only(escape_rate(sys, [1.0], noise; initial_point=start, cycles=cycles).levels).escapes == 0
        # The second component is zero on the orbit, or driven by a much larger one.
        for mu in (0.8, 0.95, 0.99)
            at_zero = DiscreteMap((x, p) -> SVector(1 + 0.5 * (x[1] - 1), mu * x[2] + (p[1] - 1)), 2, [:offset], "At zero")
            @test never_escapes(at_zero, offset_noise(0.05), [1.0, 0.0])
            for gain in (0.01, 10.0)
                driven = DiscreteMap((x, p) -> SVector(1 + mu * (x[1] - 1) + (p[1] - 1), mu * x[2] + gain * (x[1] - 1)),
                    2, [:offset], "Driven")
                @test never_escapes(driven, offset_noise(0.001), [1.0, 0.0])
            end
        end
        for center in (0.0, 1e-6)
            tiny = DiscreteMap((x, p) -> SVector(center + 0.9 * (x[1] - center) + (p[1] - 1)), 1, [:offset], "Tiny")
            @test never_escapes(tiny, offset_noise(0.05), [center])
        end
        # Far from the orbit the state moves back by a constant step, whatever the multiplier is.
        limited = DiscreteMap((x, p) -> SVector(x[1] - clamp(x[1] - 1, -0.02, 0.02) + (p[1] - 1)), 1, [:offset], "Limited")
        @test never_escapes(limited, offset_noise(0.1), [1.0])
    end

    @testset "slow decay" begin
        slow(mu) = DiscreteMap((x, p) -> SVector(1 + mu * (x[1] - 1) + (p[1] - 1)), 1, [:offset], "Slow")
        for mu in (0.999, -0.999)
            @test only(escape_rate(slow(mu), [1.0], offset_noise(0.01); initial_point=[1.0], cycles=1600).levels).escapes == 0
        end
        @test_throws "too close to a bifurcation" escape_rate(slow(0.999999), [1.0], offset_noise(0.01);
            initial_point=[1.0], cycles=1600)
    end

    @testset "repeated sequence in step with the orbit" begin
        # Only a disturbance in the cycle that leads to the upper point shifts this period-two orbit.
        flip = DiscreteMap((x, p) -> SVector((x[1] > 0 ? -one(x[1]) : one(x[1])) + 10 * (p[1] - 1)), 1, [:offset], "Flip")
        rates = map((1, 2)) do position
            kick = [n == position ? -1.0 : 0.0 for n in 1:32]
            only(escape_rate(flip, [1.0], [offset_noise(0.2; sequence=kick), offset_noise(0.001)];
                initial_point=[1.0], cycles=16_000).levels).rate
        end
        # In half of the runs the disturbance falls in that cycle, once in 32 cycles.
        @test collect(rates) ≈ [1 / 64, 1 / 64] rtol = 0.05
        # The positions are also covered when the sequence is not the first source.
        kick = [n == 1 ? -1.0 : 0.0 for n in 1:48]
        second = only(escape_rate(flip, [1.0], [offset_noise(0.001), offset_noise(0.2; sequence=kick)];
            initial_point=[1.0], cycles=19_200).levels)
        @test second.rate ≈ 1 / 96 rtol = 0.05
        @test_throws "at least one random" escape_rate(flip, [1.0], offset_noise(0.2; sequence=[0, 1]);
            initial_point=[1.0])
        # The orbit is shifted once, during the cycles that are not recorded.
        shifted = cycle_noise_regime(flip, [1.0], offset_noise(0.2; sequence=[0, -1]); initial_point=[1.0])
        @test (shifted.regime, shifted.escapes) == (:intermittent, 1)
    end

    @testset "average over a repeated sequence" begin
        flip = DiscreteMap((x, p) -> SVector((x[1] > 0 ? -one(x[1]) : one(x[1])) + 10 * (p[1] - 1)), 1, [:offset], "Flip")
        kick = [n == 1 ? -1.0 : 0.0 for n in 1:32]
        rate(cycles) = only(escape_rate(flip, [1.0], [offset_noise(0.2; sequence=kick), offset_noise(0.001)];
            initial_point=[1.0], cycles=cycles).levels).rate
        # Half of the runs have no escapes, and the others have many more than 100.
        @test rate(320_000) ≈ 1 / 64 rtol = 0.01

        # The noise can pass the threshold only during the first tenth of the sequence, and the whole
        # sequence is longer than one run.
        segment = [n <= 10_000 ? 1.0 : 0.0 for n in 1:100_000]
        level = only(escape_rate(trap(), [1.0], [offset_noise(0.2; sequence=segment), offset_noise(0.04)];
            initial_point=[0.1], cycles=800_000).levels)
        @test matches(level, 0.1 * normal_tail(0.1 / 0.04))
        @test_throws "cycles must be >= 100000" escape_rate(trap(), [1.0],
            [offset_noise(0.2; sequence=segment), offset_noise(0.04)]; initial_point=[0.1], cycles=99_999)

        @test_throws "cycles must be >= 64" rate(63)
        @test rate(64) ≈ 1 / 64

        # Only a disturbance at one of the nine orbit points matters.
        counter = DiscreteMap((x, p) -> SVector(mod(round(x[1]) + 1, 9) + (round(x[1]) == 0 ? 1 : 0) * 10 * (p[1] - 1)), 1, [:offset], "Counter")
        for position in (1, 8, 9)
            push = [n == position ? 1.0 : 0.0 for n in 1:9]
            level = only(escape_rate(counter, [1.0], [offset_noise(0.1; sequence=push), offset_noise(1e-6)];
                initial_point=[0.0], cycles=18 * 90).levels)
            @test level.rate ≈ 1 / 81
        end
    end

    @testset "escape in the last cycle" begin
        flip = DiscreteMap((x, p) -> SVector((x[1] > 0 ? -one(x[1]) : one(x[1])) + 10 * (p[1] - 1)), 1, [:offset], "Flip")
        for position in 38:2:40
            sequence = [n == position ? -1.0 : 0.0 for n in 1:40]
            result = cycle_noise_regime(flip, [1.0], offset_noise(0.2; sequence=sequence); initial_point=[1.0],
                cycles=40, transient=0)
            @test (result.regime, result.escapes) == (:intermittent, 1)
        end
    end

    @testset "exponent of a driven system" begin
        logistic(x, p) = p[1] * x * (1 - x)
        filter_first = DiscreteMap((x, p) -> SVector(0.5 * x[1] + x[2], logistic(x[2], p)), 2, [:gain], "Filter first")
        filter_last = DiscreteMap((x, p) -> SVector(logistic(x[1], p), 0.5 * x[2] + x[1]), 2, [:gain], "Filter last")
        results = [cycle_noise_regime(sys, [3.9], CycleNoise(:gain, 0.001); initial_point=[0.3, 0.3])
                   for sys in (filter_first, filter_last)]
        @test all(result -> result.regime === :chaotic, results)
        @test results[1].exponent ≈ results[2].exponent rtol = 1e-3
    end

    @testset "distance from a switching border" begin
        margin(events) = cycle_noise_regime(trap(events=events), [1.0], offset_noise(0.05); initial_point=[0.1]).border_margin
        state_border = SwitchingEvent("threshold", (x, p) -> 0.3 - x[1])
        noisy_border = SwitchingEvent("noisy threshold", (x, p) -> 0.2 + (p[1] - 1) - x[1])
        @test margin([state_border]) ≈ 0.3 / 0.05 rtol = 0.02
        # The state and the offset of the present cycle are independent, so their variances add.
        @test margin([noisy_border]) ≈ 0.2 / (0.05 * sqrt(2)) rtol = 0.02
        @test margin([state_border, noisy_border]) == margin([noisy_border])
    end

    @testset "random numbers" begin
        sys = DiscreteMap((x, p) -> 0.5 * x .+ SVector(p[1], p[2]), 2, [:a, :b], "Two inputs")
        params = [1.0, 3.7]
        sources(noise; run=1, offset=0) = DynamicsKit._noise_sources(sys, params, noise, UInt64(1), run, offset)
        function noisy(noise, cycle; options...)
            drawn = sources(noise; options...)
            return DynamicsKit._apply_noise!(zeros(2), params, drawn,
                DynamicsKit._draw_deviations!(zeros(length(drawn)), drawn, cycle))
        end
        a, b = CycleNoise(:a, 0.01), CycleNoise(:b, 0.02)
        @test all(noisy([CycleNoise(:a, 0.0), CycleNoise(:b, 0.0; kind=:edge)], n) == params for n in 1:100)
        @test noisy([a], 5)[1] == noisy([a, b], 5)[1] == noisy([b, a], 5)[1]
        @test noisy([a], 5) != noisy([a], 5; run=2)
        draws = [noisy([a, b], n) ./ params .- 1 for n in 1:100_000]
        first_draws, second_draws = first.(draws), last.(draws)
        @test abs(mean(first_draws)) < 1e-4
        @test std(first_draws) ≈ 0.01 rtol = 0.02
        @test std(second_draws) ≈ 0.02 rtol = 0.02
        @test abs(cor(first_draws, second_draws)) < 0.02
        @test abs(cor(first_draws[1:end-1], first_draws[2:end])) < 0.02
        # The errors of the two edges of a period belong to the neighbouring periods as well.
        edge = [noisy([CycleNoise(:a, 0.01; kind=:edge)], n)[1] - 1 for n in 1:100_000]
        @test std(edge) ≈ 0.01 * sqrt(2) rtol = 0.02
        @test cor(edge[1:end-1], edge[2:end]) ≈ -0.5 atol = 0.02
        @test abs(sum(edge)) < 0.1
        ramp = CycleNoise(:a, 0.1; sequence=[0, 1, 2, 3])
        @test [noisy([ramp], n)[1] for n in 1:5] ≈ [1.0, 1.1, 1.2, 1.3, 1.0]
        @test noisy([ramp], 1; offset=2)[1] ≈ 1.2
    end

    @testset "boost converter in the period-three window" begin
        sys = boost_converter(clock_parameter=true)
        params = [4.87, 10.0, 20.0, 0.0, 100e-6]
        regime(noise; options...) = cycle_noise_regime(sys, params, noise; initial_point=[15.0, 0.8], options...)
        quiet = regime(CycleNoise(:T, 0.0))
        @test quiet.regime === :periodic
        @test size(quiet.orbit) == (2, 3)
        @test maximum(quiet.scatter) < 1e-10
        @test quiet.exponent ≈ log(quiet.noise_free.multiplier) / 3 atol = 1e-4

        clock = regime(CycleNoise(:T, 0.003))
        reference = regime(CycleNoise(:Iref, 0.003))
        @test clock.regime === :periodic
        @test clock.scatter ≈ clock.predicted_scatter rtol = 0.05
        @test 2 < clock.border_margin < 3
        @test reference.regime === :chaotic
        @test regime(CycleNoise(:Iref, 0.001)).regime === :intermittent
        @test regime(CycleNoise(:T, 0.001)).border_margin ≈ 3 * clock.border_margin rtol = 0.02

        rates = escape_rate(sys, params, CycleNoise(:T, 0.001); initial_point=[15.0, 0.8], factors=[3, 5, 6],
            cycles=1_600_000).levels
        @test rates[1].escapes == 0
        @test rates[2].rate ≈ 1.6e-4 rtol = 0.2
        @test rates[3].rate ≈ 1.0e-3 rtol = 0.2

        chaotic = [2.9, 10.0, 20.0, 0.0, 100e-6]
        @test cycle_noise_regime(sys, chaotic, CycleNoise(:T, 0.01); initial_point=[15.0, 0.8]).regime === :chaotic
        @test_throws "needs a stable periodic orbit" escape_rate(sys, chaotic, CycleNoise(:T, 0.01); initial_point=[15.0, 0.8])
    end

    @testset "generated buck converter in period one" begin
        sys = switching_map(buck_converter_description(clock_parameter=true, blanking=1e-7))
        noise = [CycleNoise(:T, 0.001; kind=:edge), CycleNoise(:Iref, 0.001)]
        params = [2.0, 12.0, 2e-6]
        result = cycle_noise_regime(sys, params, noise; initial_point=[1.0, 1.0], cycles=20_000)
        @test result.noise_free.period == 1
        @test result.regime === :periodic
        @test result.border_margin > 4
        @test result.scatter ≈ result.predicted_scatter rtol = 0.02
    end

    @testset "acceptable noise" begin
        result = escape_rate(trap(), [1.0], offset_noise(0.1); initial_point=[0.1], factors=[0.4, 0.8, 1.2],
            cycles=400_000)
        limit(cycles; options...) = acceptable_noise(result, cycles; options...).factor
        @test limit(1000) == 0.4
        @test limit(100; probability=0.05) == 0.8
        @test limit(1; probability=0.05) == 1.2
        @test limit(1000; probability=0.99) == 0.8
        @test only(acceptable_noise(result, 1000).noise).amplitude ≈ 0.04
        # A level passes only when the upper limit of its rate does.
        (; rate, upper) = result.levels[2]
        @test limit(-log(0.95) / (0.9 * rate + 0.1 * upper)) == 0.4
        @test limit(-log(0.95) / (1.1 * upper)) == 0.8
        @test_throws "at least 5.841e6 cycles" acceptable_noise(result, 100_000)
        loud = escape_rate(trap(), [1.0], offset_noise(0.1); initial_point=[0.1], cycles=400_000)
        @test acceptable_noise(loud, 1000).factor == 0
        @test only(acceptable_noise(loud, 1000).noise).amplitude == 0
        @test acceptable_noise(escape_rate(trap(), [1.0], offset_noise(0.001); initial_point=[0.1], cycles=1600,
            confidence=0.01), 100; probability=0.9).factor == 1
        # A run of 100 cycles says nothing about 101 cycles.
        @test_throws "at least 1616.0 cycles" acceptable_noise(escape_rate(trap(), [1.0], offset_noise(0.001);
            initial_point=[0.1], cycles=1600, confidence=0.01), 101; probability=0.9)
        for bad in (() -> acceptable_noise(result, 0), () -> acceptable_noise(result, Inf), () -> acceptable_noise(result, 1e300), () -> acceptable_noise(result, 10; probability=1))
            @test_throws ArgumentError bad()
        end
    end

    @testset "invalid input" begin
        @test_throws "kind must be" CycleNoise(:T, 0.01; kind=:white)
        @test_throws "sequence is required" CycleNoise(:T, 0.01; kind=:sequence)
        @test_throws "not used otherwise" CycleNoise(:T, 0.01; kind=:edge, sequence=[1.0])
        @test_throws "too large" CycleNoise(:T, 0.2)
        @test_throws "too large" CycleNoise(:T, 0.1; kind=:edge)
        @test_throws "too large" CycleNoise(:T, 0.5; sequence=[1, -2])
        @test_throws "must be finite" CycleNoise(:T, 0.5; sequence=[NaN])
        @test_throws "finite and >= 0" CycleNoise(:T, -0.1)
        regime(sys, params, noise, config=OperatingPointConfig(); options...) =
            cycle_noise_regime(sys, params, noise, config; initial_point=[0.1], options...)
        @test_throws "has no parameter gain" regime(trap(), [1.0], CycleNoise(:gain, 0.01))
        hint = try
            regime(trap(), [1.0], CycleNoise(:gain, 0.01))
        catch err
            err.msg
        end
        @test !occursin("clock_parameter", hint)
        @test_throws "clock_parameter=true" cycle_noise_regime(boost_converter(), [4.87], CycleNoise(:T, 0.01);
            initial_point=[15.0, 0.8])
        @test_throws "must contain a value for T" cycle_noise_regime(boost_converter(clock_parameter=true), [4.87],
            CycleNoise(:T, 0.01); initial_point=[15.0, 0.8])
        @test_throws "is zero" regime(trap(), [0.0], offset_noise(0.01))
        @test_throws "must not be empty" regime(trap(), [1.0], CycleNoise[])
        @test_throws "twice" regime(trap(), [1.0], [offset_noise(0.01), offset_noise(0.02)])
        @test_throws "confirmation=:stability" regime(trap(), [1.0], offset_noise(0.01), OperatingPointConfig(confirmation=:none))
        @test_throws "cycles must be" regime(trap(), [1.0], offset_noise(0.01); cycles=5)
        @test_throws "transient >= 0" regime(trap(), [1.0], offset_noise(0.01); transient=-1)
        @test_throws "times the period 3" cycle_noise_regime(boost_converter(), [4.87], CycleNoise(:Iref, 0.001);
            initial_point=[15.0, 0.8], cycles=50)
        @test_throws "2 parameters given" regime(trap(), [1.0, 2.0], offset_noise(0.01))
        @test_throws "too large together" regime(trap(), [1.0], [offset_noise(0.1), offset_noise(0.9; sequence=[-1])])
        typed = DiscreteMap((x, p) -> SVector(0.5 * x[1] + Float64(p[1])), 1, [:offset], "Typed")
        @test_throws "must accept ForwardDiff" regime(typed, [1.0], offset_noise(0.01))
        @test DynamicsKit._noise_regime(0.0, 0.1, 0, NaN) === :undetermined
        @test DynamicsKit._noise_regime(NaN, 0.0, 0, NaN) === :undetermined
        @test_throws "seed" regime(trap(), [1.0], offset_noise(0.01); seed=-1)
        @test_throws "pass initial_point" cycle_noise_regime(trap(), [1.0], offset_noise(0.01))
        rate(; options...) = escape_rate(trap(), [1.0], offset_noise(0.01); initial_point=[0.1], options...)
        @test_throws "factors" rate(factors=Float64[])
        @test_throws "too large" rate(factors=[100])
        @test_throws "confidence" rate(confidence=1.0)
        @test_throws "cycles" rate(cycles=1)
    end

    @testset "serialization" begin
        noise = [offset_noise(0.1), offset_noise(0.01; sequence=[1, -1])]
        henon = DiscreteMap((x, p) -> SVector(p[1] - 1.4 * x[1]^2 + x[2], 0.3 * x[1]), 2, [:offset], "Hénon")
        cases = ((trap(), noise, :irregular), (trap(far=1e9), noise, :diverged), (henon, [offset_noise(0.001)], :chaotic))
        for (sys, sources, regime) in cases
            result = cycle_noise_regime(sys, [1.0], sources; initial_point=zeros(sys.dim) .+ 0.1, cycles=1000)
            @test result.regime === regime
            data = serialize_cycle_noise_result(result)
            restored = deserialize_cycle_noise_result(data)
            @test isequal(serialize_cycle_noise_result(restored), data)
            @test isequal(restored.scatter, result.scatter) && size(restored.orbit) == size(result.orbit)
            @test restored.initial_point == result.initial_point
            @test restored.noise_free.final_state == result.noise_free.final_state
            @test [n.sequence for n in restored.noise] == [n.sequence for n in result.noise]
        end
        result = escape_rate(trap(), [1.0], noise; initial_point=[0.1], cycles=1600)
        data = serialize_escape_rate_result(result)
        restored = deserialize_escape_rate_result(data)
        @test serialize_escape_rate_result(restored) == data
        @test restored.levels == result.levels && restored.initial_point == [0.1]
        @test acceptable_noise(restored, 1).factor == acceptable_noise(result, 1).factor
        @test_throws "Unsupported escape rate format" deserialize_escape_rate_result(Dict("format" => "x"))
        @test_throws "Unsupported cycle noise format" deserialize_cycle_noise_result(Dict("format" => "x"))
        broken = serialize_cycle_noise_result(cycle_noise_regime(trap(), [1.0], noise; initial_point=[0.1], cycles=100))
        broken["scatter"] = Any[]
        @test_throws "inconsistent" deserialize_cycle_noise_result(broken)
    end
end
