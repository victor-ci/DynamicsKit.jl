@testset "Widest acceptable tolerance" begin
    # Sends the orbit to a fixed point, to a period-two orbit, to chaos or to infinity, as chosen by p[1].
    function selected_regime(x, p)
        p[1] == 1 && return SVector(0.5 * x[1])
        p[1] == 2 && return SVector(-1.5 * x[1] + 0.5 * x[1]^3)
        p[1] == 0 && return SVector(3.99 * x[1] * (1 - x[1]))
        return SVector(2.0 * x[1] + 1.0)
    end
    selector = DiscreteMap(selected_regime, 1, [:regime], "Selector")
    start = (initial_points=[[0.3]],)
    chaotic(point) = point.period == 0
    fixed(point) = point.period == 1
    choose(works) = v -> (selector, [works(v) ? 1.0 : 2.0])
    decisions(result) = [(test.tolerances, test.decision) for test in result.tests]
    judged(limits, outcomes, accept) = DynamicsKit._judge_circuits(accept, reshape(outcomes, :, 1), [limits])
    point(period, status, closure) = OperatingPointResult(period, status, closure, 0.0, NaN, false, [0.0])

    @testset "limits at each checkpoint" begin
        limits = DynamicsKit._tolerance_checkpoints(0.05, 0.05, 1000)
        @test [limit.circuits for limit in limits] == [90, 180, 360, 720, 1000]
        @test [limit.accept_up_to for limit in limits] == [0, 2, 8, 22, 34]
        @test [limit.reject_from for limit in limits] == [11, 17, 29, 51, 68]
        @test only(DynamicsKit._tolerance_checkpoints(0.05, 0.05, 59)).circuits == 59
        @test_throws ArgumentError DynamicsKit._tolerance_checkpoints(0.05, 0.05, 58)
        @test_throws ArgumentError DynamicsKit._tolerance_checkpoints(1e-20, 0.05, 1000)
    end

    # Exact probabilities of the two decisions for a true rejected fraction p.
    function decision_probabilities(limits, p)
        pending, tested = Dict(0 => 1.0), 0
        accepted = rejected = 0.0
        for limit in limits
            added = limit.circuits - tested
            weights = accumulate((w, j) -> w * (added - j + 1) / j * p / (1 - p), 1:added; init=(1 - p)^added)
            pushfirst!(weights, (1 - p)^added)
            next = Dict{Int, Float64}()
            for (k, weight) in pending, j in 0:added
                probability = weight * weights[j + 1]
                if k + j <= limit.accept_up_to
                    accepted += probability
                elseif k + j >= limit.reject_from
                    rejected += probability
                else
                    next[k + j] = get(next, k + j, 0.0) + probability
                end
            end
            pending, tested = next, limit.circuits
        end
        return accepted, rejected
    end

    @testset "error rates at the limit" begin
        for (max_rejected, level, n) in ((0.05, 0.05, 1000), (0.05, 0.05, 59), (0.05, 0.0125, 1000),
                                         (0.01, 0.05, 2000), (0.2, 0.05, 500), (0.5, 0.1, 40))
            limits = DynamicsKit._tolerance_checkpoints(max_rejected, level, n)
            accepted, rejected = decision_probabilities(limits, max_rejected)
            @test accepted <= level
            @test rejected <= level
        end
        for n in 59:150
            limits = DynamicsKit._tolerance_checkpoints(0.05, 0.05, n)
            @test last(limits).circuits == n && last(limits).accept_up_to >= 0
            @test maximum(decision_probabilities(limits, 0.05)) <= 0.05
        end
        limits = DynamicsKit._tolerance_checkpoints(0.05, 0.05, 1000)
        @test first(decision_probabilities(limits, 0.01)) > 0.999
        @test last(decision_probabilities(limits, 0.11)) > 0.999
    end

    @testset "the search stops at the first grade that fails" begin
        # Circuits with a deviation between 2 % and 3 % fail. The rejected fraction is 0 for the 2 % grade,
        # 1/3 for 3 %, 1/10 for 10 % and 1/50 for 50 %.
        build = choose(v -> !(0.02 < abs(v.C - 1) < 0.03))
        part = [CircuitPart(:C, 1.0, 0.05)]
        result = widest_tolerance(build, part, :C => [0.5, 0.01, 0.02, 0.03, 0.1]; accept=fixed, start...)
        @test decisions(result) == [([0.01], :accepted), ([0.02], :accepted), ([0.03], :rejected)]
        @test result.widest == [[0.02]]
        @test result.grades == [[0.01, 0.02, 0.03, 0.1, 0.5]]
        wide_only = widest_tolerance(build, part, :C => [0.5]; accept=fixed, start...)
        @test wide_only.widest == [[0.5]]
        none = widest_tolerance(build, part, :C => [0.03, 0.5]; accept=fixed, start...)
        @test isempty(none.widest)
        @test length(none.tests) == 1
        @test only(widest_tolerance_summary(none)) == (tolerances=[0.03], decision=:rejected, circuits=90,
            rejected=only(none.tests).rejected, doubtful=0)
    end

    @testset "the search stops at an undecided grade" begin
        # At 4 % the rejected fraction equals the limit of 5 %.
        result = widest_tolerance(choose(v -> abs(v.C - 1) < 0.038), [CircuitPart(:C, 1.0, 0.05)],
            :C => [0.01, 0.04, 0.05]; accept=fixed, start...)
        @test decisions(result) == [([0.01], :accepted), ([0.04], :undecided)]
        @test result.widest == [[0.01]]
        @test [entry.circuits for entry in widest_tolerance_summary(result)] == [90, 1000]
    end

    @testset "settings reach the search" begin
        config = OperatingPointConfig(max_period=4, iterations=300)
        result = widest_tolerance(choose(_ -> true), [CircuitPart(:C, 1.0, 0.05)], :C => [0.01], config;
            accept=fixed, max_rejected=0.2, confidence=0.9, n=200, seed=7, start...)
        @test result.checkpoints == DynamicsKit._tolerance_checkpoints(0.2, 1 - 0.9, 200)
        @test (result.max_rejected, result.confidence, result.seed) == (0.2, 0.9, 7)
        @test only(result.tests).monte_carlo.config == config
    end

    @testset "several groups" begin
        parts = [CircuitPart(:R, 1.0, 0.01), CircuitPart(:C, 1.0, 0.01), CircuitPart(:L, 1.0, 0.2)]
        # Works while the two deviations add up to at most 6 %.
        build = choose(v -> abs(v.R - 1) + abs(v.C - 1) <= 0.06)
        result = widest_tolerance(build, parts, [:R => [0.01, 0.05], :C => [0.01, 0.05, 0.1]];
            accept=fixed, start...)
        @test decisions(result) == [([0.01, 0.01], :accepted), ([0.05, 0.01], :accepted),
            ([0.01, 0.05], :accepted), ([0.05, 0.05], :rejected), ([0.01, 0.1], :rejected)]
        @test result.widest == [[0.05, 0.01], [0.01, 0.05]]
        @test result.checkpoints == DynamicsKit._tolerance_checkpoints(0.05, (1 - 0.95) / 2, 1000)
        # The test at (5 %, 5 %) is skipped because its neighbour (5 %, 1 %) fails.
        only_R = widest_tolerance(choose(v -> abs(v.R - 1) <= 0.02), parts,
            [:R => [0.01, 0.05], :C => [0.01, 0.05]]; accept=fixed, start...)
        @test decisions(only_R) == [([0.01, 0.01], :accepted), ([0.05, 0.01], :rejected), ([0.01, 0.05], :accepted)]
        @test only_R.widest == [[0.01, 0.05]]
        first_parts = first(result.tests).monte_carlo.parts
        @test [part.tolerance for part in first_parts] == [0.01, 0.01, 0.2]
    end

    @testset "each test can be repeated on its own" begin
        build = choose(v -> abs(v.C - 1) < 0.02)
        part = [CircuitPart(:C, 1.0, 0.05)]
        search(grades; options...) = widest_tolerance(build, part, :C => grades; accept=fixed, start..., options...)
        result = search([0.01, 0.021])
        for test in result.tests
            stored = test.monte_carlo
            again = component_monte_carlo(build, stored.parts; n=size(stored.values, 1), seed=stored.seed, start...)
            @test again.values == stored.values
            @test size(stored.outcomes, 1) == length(stored.parameters) == size(stored.values, 1)
            @test test.rejected == size(stored.values, 1) - accepted_fraction(fixed, stored).accepted
        end
        @test allunique(test.monte_carlo.seed for test in result.tests)
        @test search([0.005, 0.01, 0.021]).tests[2].monte_carlo.values == result.tests[1].monte_carlo.values
        @test search([0.01]; seed=2).tests[1].monte_carlo.values != result.tests[1].monte_carlo.values
        @test search([0.01, 0.021]; threaded=false).tests[2].monte_carlo.values ==
            result.tests[2].monte_carlo.values
    end

    @testset "lot and sorted parts keep their proportions" begin
        scaled = DynamicsKit._with_grade(CircuitPart(:C, 1.0, 0.01; lot=:reel, lot_tolerance=0.03), 0.08)
        @test scaled.tolerance ≈ 0.02 && scaled.lot_tolerance ≈ 0.06
        @test DynamicsKit._with_grade(CircuitPart(:C, 1.0, 0.1; excluded=0.05), 0.02).excluded ≈ 0.01
        @test DynamicsKit._with_grade(CircuitPart(:C, 1.0, 0.0), 0.02).tolerance == 0.02
        regraded = DynamicsKit._with_grade(CircuitPart(:C, 3.0, 0.1; distribution=:gaussian), 0.02)
        @test (regraded.name, regraded.nominal, regraded.distribution) == (:C, 3.0, :gaussian)
    end

    @testset "unconfirmed orbits count against the decision" begin
        limits = (circuits=100, accept_up_to=5, reject_from=20)
        chaos = point(0, :aperiodic_or_high_period, 0)
        periodic = point(4, :periodic, 4)
        unconfirmed = point(0, :aperiodic_or_high_period, 4)
        mixture(periods, closures) =
            [fill(periodic, periods); fill(unconfirmed, closures); fill(chaos, 100 - periods - closures)]
        @test judged(limits, mixture(5, 0), chaotic) == (decision=:accepted, rejected=5, doubtful=0)
        @test judged(limits, mixture(5, 1), chaotic) == (decision=:undecided, rejected=5, doubtful=1)
        @test judged(limits, mixture(20, 30), chaotic) == (decision=:rejected, rejected=20, doubtful=30)
        @test judged(limits, mixture(19, 1), chaotic).decision === :undecided
        # The confirmed period may be a divisor of the period of the closure.
        @test judged(limits, mixture(0, 100), fixed) == (decision=:undecided, rejected=100, doubtful=100)
        @test judged(limits, mixture(0, 100), result -> result.period != 1).decision === :undecided
        from_two_states(first_state, second_state) =
            DynamicsKit._judge_circuits(chaotic, repeat([first_state second_state], 100), [limits])
        @test from_two_states(chaos, periodic) == (decision=:rejected, rejected=100, doubtful=0)
        @test from_two_states(chaos, unconfirmed) == (decision=:undecided, rejected=0, doubtful=100)
        @test from_two_states(unconfirmed, periodic) == (decision=:rejected, rejected=100, doubtful=0)
        @test from_two_states(chaos, chaos).decision === :accepted
        diverged = point(0, :diverged, 0)
        @test judged(limits, fill(diverged, 100), _ -> true) == (decision=:rejected, rejected=100, doubtful=0)
    end

    @testset "part influence" begin
        parts = [CircuitPart(:A, 1.0, 0.05), CircuitPart(:B, 1.0, 0.05), CircuitPart(:fixed, 1.0, 0.0)]
        run(works; options...) = component_monte_carlo(choose(works), parts; n=600, seed=2, start..., options...)
        for works in (v -> v.B < 1.03, v -> abs(v.B - 1) < 0.03)
            ranking = part_influence(fixed, run(works))
            @test first(ranking).part === :B
            @test first(ranking).separation > 0.9
            @test all(entry -> entry.separation < entry.chance_level, ranking[2:3])
        end
        rejected = 600 - accepted_fraction(fixed, run(v -> v.B < 1.03)).accepted
        @test first(part_influence(fixed, run(v -> v.B < 1.03))).chance_level ≈
            sqrt(log(2 * 6 / 0.05) / 2 * (1 / rejected + 1 / (600 - rejected)))
        @test isempty(part_influence(fixed, run(_ -> true)))
        single, lots = (part_influence(fixed, run(v -> v.B < 1.03; circuits_per_lot=m)) for m in (1, 4))
        @test (last(single).part, last(single).separation) == (:fixed, 0.0)
        @test first(lots).chance_level ≈ 2 * first(single).chance_level
    end

    @testset "boost converter in its chaotic band" begin
        parts = [CircuitPart(:L, 1.5e-3, 0.10), CircuitPart(:C, 10e-6, 0.20), CircuitPart(:Iref, 1.0, 0.01)]
        build(v) = (boost_converter(L=v.L, C=v.C, T=50e-6), [v.Iref, 6.4, 40.0, 0.0])
        result = widest_tolerance(build, parts, [:L => [0.1], :C => [0.1, 0.2]]; accept=chaotic,
            initial_points=[[9.6, 0.8]])
        @test result.widest == [[0.1, 0.2]]
    end

    @testset "settings are validated" begin
        parts = [CircuitPart(:R, 1.0, 0.01), CircuitPart(:Is, 1.0, 1.0; distribution=:loguniform)]
        search(grades; options...) =
            widest_tolerance(choose(_ -> true), parts, grades; accept=fixed, start..., options...)
        @test_throws ArgumentError search(:C => [0.01])
        @test_throws ArgumentError search(:Is => [0.01])
        @test_throws ArgumentError search([:R => [0.01], :R => [0.02]])
        @test_throws ArgumentError search(:R => Float64[])
        @test_throws ArgumentError search(Symbol[] => [0.01])
        @test_throws ArgumentError search(Pair{Symbol, Vector{Float64}}[])
        @test_throws ArgumentError search(:R => [0.01, 5])
        @test_throws ArgumentError search(:R => [0.01]; max_rejected=0)
        @test_throws ArgumentError search(:R => [0.01]; confidence=1)
        @test_throws ArgumentError search(:R => [0.01]; n=50)
        @test_throws MethodError search(:R => [0.01]; circuits_per_lot=2)
        @test_throws MethodError search(:R => [0.01]; checkpoints=(10,))
        @test_throws MethodError component_monte_carlo(choose(_ -> true), parts; n=20, checkpoints=(5,), start...)
    end

    @testset "serialization" begin
        parts = [CircuitPart(:R, 1.0, 0.01), CircuitPart(:C, 1.0, 0.01)]
        result = widest_tolerance(choose(v -> v.C < 1.02), parts, [:R => [0.01], :C => [0.01, 0.05]];
            accept=fixed, start...)
        restored = deserialize_widest_tolerance_result(serialize_widest_tolerance_result(result))
        for name in (:groups, :grades, :widest, :checkpoints, :max_rejected, :confidence, :seed)
            @test getfield(restored, name) == getfield(result, name)
        end
        @test decisions(restored) == decisions(result)
        @test [(t.rejected, t.doubtful) for t in restored.tests] == [(t.rejected, t.doubtful) for t in result.tests]
        @test restored.tests[2].monte_carlo.values == result.tests[2].monte_carlo.values
        @test part_influence(fixed, restored.tests[2].monte_carlo) ==
            part_influence(fixed, result.tests[2].monte_carlo)
        @test_throws ErrorException deserialize_widest_tolerance_result(Dict("format" => "widest-tolerance-v0"))
    end
end
