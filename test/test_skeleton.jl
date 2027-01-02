# An array that computes its elements and has none at integer positions, like some interpolations.
struct ComputedCurve <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(curve::ComputedCurve) = size(curve.values)
Base.getindex(curve::ComputedCurve, i::Int) = throw(BoundsError(curve, i))

@enum CaptureMode FirstMode=1 SecondMode=2

# A number that cannot be converted to Float64.
struct OpaqueNumber <: AbstractFloat end

# Empties the stored result, so that a search that reads the file returns no orbits.
function remove_stored_orbits(file)
    payload = DynamicsKit.JLD2.load(file)
    DynamicsKit.JLD2.jldsave(file; results=Any[], metadata=payload["metadata"], inputs=payload["inputs"])
end

@testset "Periodic skeleton" begin
    @testset "Hénon skeleton at a=1.2" begin
        sys = henon_map()

        results = find_periodic_skeleton(sys, [1, 2], 1.2;
                                         n_initial=10,
                                         search_min=[-2.0, -1.0],
                                         search_max=[2.0, 1.0],
                                         params=[1.2],
                                         tol=1e-10)

        @test length(results) > 0

        # Should find at least a period-1 fixed point
        period1 = filter(r -> r.period == 1, results)
        @test length(period1) >= 1

        # Verify found points are actual fixed points
        for r in results
            sv = SVector{2}(r.point)
            for _ in 1:r.period
                sv = sys.f(sv, [1.2])
            end
            @test isapprox(norm(Array(sv) .- r.point), 0.0; atol=1e-8)
        end
    end

    @testset "Hénon skeleton finds multiple periods" begin
        sys = henon_map()

        results = find_periodic_skeleton(sys, 1:4, 1.2;
                                         n_initial=12,
                                         search_min=[-2.0, -1.0],
                                         search_max=[2.0, 1.0],
                                         params=[1.2],
                                         tol=1e-10)

        found_periods = unique([r.period for r in results])
        @test length(found_periods) >= 2  # should find at least period 1 and 2
    end

    @testset "Discrete skeleton accepts seed points" begin
        sys = henon_map()
        a = 0.3
        x_star = (-0.7 + sqrt(0.49 + 4 * a)) / (2 * a)
        y_star = 0.3 * x_star

        seeded_points = DynamicsKit._skeleton_initial_points(
            [-2.0, -1.0],
            [2.0, 1.0],
            6;
            min_grid=3,
            seed_points=[[x_star, y_star], [x_star + 1e-3, y_star + 1e-3], [5.0, -5.0]]
        )
        @test any(p -> isapprox(p[1], x_star; atol=1e-12) && isapprox(p[2], y_star; atol=1e-12), seeded_points)
        @test any(p -> isapprox(p[1], 2.0; atol=1e-12) && isapprox(p[2], -1.0; atol=1e-12), seeded_points)
        @test count(p -> norm(p .- [x_star, y_star]) < 5e-3, seeded_points) == 1
        @test length(seeded_points) < 36
    end

    @testset "A single starting point lies in the middle of the box" begin
        box = (search_min=[0.0, 0.0], search_max=[1.5, 0.5])
        found = only(find_periodic_skeleton(henon_map(), [1], 1.2; n_initial=1, box..., params=[1.2], tol=1e-10))
        @test found.point[1] ≈ (-0.7 + sqrt(0.49 + 4.8)) / 2.4 atol=1e-8
        @test DynamicsKit._skeleton_initial_points([0.0, 0.0], [1.5, 0.5], 1; min_grid=4) == [[0.75, 0.25]]
    end

    @testset "Seed points clamp against static-array search bounds" begin
        # With SVector bounds, `clamp.(raw, lo, hi)` broadcasts to a SizedVector;
        # `_push_unique_seed_point!` requires Vector{Float64}, so the clamped
        # point must be materialized before dispatch.
        lo = DynamicsKit.StaticArrays.SVector(-2.0, -1.0)
        hi = DynamicsKit.StaticArrays.SVector(2.0, 1.0)
        prepared = DynamicsKit._prepare_seed_points([[0.5, 0.2], [5.0, -5.0]], lo, hi, 6)
        @test prepared == [[0.5, 0.2], [2.0, -1.0]]
        @test all(p -> p isa Vector{Float64}, prepared)
    end

    @testset "Continuous-time skeleton via Poincaré map" begin
        sys = radial_oscillator()

        results = find_periodic_skeleton(sys, [1], 0.36;
                                         n_initial=6,
                                         tol=1e-8,
                                         max_iter=30)

        @test length(results) >= 1
        stable_seeds = filter(seed -> seed.stable, results)
        @test !isempty(stable_seeds)
        seed = first(stable_seeds)
        @test seed.period == 1
        @test isapprox(seed.point[1], -sqrt(0.36); atol=0.15)
        @test seed.stable
    end

    @testset "An equilibrium on the section is not listed as an orbit" begin
        orbit = only(find_periodic_skeleton(vilnius_oscillator(), [1], 0.3; params=[0.3, 30.0, 0.2]))
        @test orbit.point ≈ [-46.97, 22.73] atol=0.01

        # At small parameters, the cycle and the equilibrium at the origin are close and less accurate.
        for p in (1e-5, 1e-4, 1e-2)
            orbit = only(find_periodic_skeleton(radial_oscillator(), [1], p; search_min=[-2sqrt(p)],
                                                search_max=[2sqrt(p)]))
            @test orbit.point ≈ [-sqrt(p)] rtol=0.01
        end

        # A small cycle is listed if the third state decays very slowly.
        sys = ContinuousODE((du, u, p, t) -> begin
            radial = p[1] - 1e5 * (u[1]^2 + u[2]^2)
            du[1] = u[2] + u[1] * radial
            du[2] = -u[1] + u[2] * radial
            du[3] = -1e-6 * u[3]
            nothing
        end, 3, PoincareSection((u, t, i) -> u[2]; direction=:up, projection=[1, 3], template=zeros(3)), [:p],
                            "Slow state"; tspan_hint=7.0)
        orbits = find_periodic_skeleton(sys, [1], 0.1; search_min=[-2e-3, 0.0], search_max=[-5e-4, 1e-9])
        @test any(orbit -> isapprox(orbit.point, [-1e-3, 0.0]; atol=1e-5), orbits)
    end

    @testset "Orbits of a piecewise-linear flow are found and listed once" begin
        sys = colpitts_simple_oscillator(tspan_hint=2e-5)
        for (capacitance, value, index) in ((1e-8, 265.0, 3), (20e-9, 5.0, 4))
            orbits = find_periodic_skeleton(sys, [1, 2], value; param_index=index,
                                            params=[capacitance, capacitance, 265.0, 5.0, 5.0])
            @test sort([orbit.period for orbit in orbits]) == [1, 2]
        end
    end

    @testset "Internal helpers" begin
        # Test _is_unique
        @test DynamicsKit._is_unique([1.0, 2.0], Vector{Float64}[], 0.1)
        @test DynamicsKit._is_unique([1.0, 2.0], [[3.0, 4.0]], 0.1)
        @test !DynamicsKit._is_unique([1.0, 2.0], [[1.0, 2.0001]], 0.01)

        seeded_points = DynamicsKit._skeleton_initial_points(
            [-2.0, -1.0],
            [2.0, 1.0],
            6;
            min_grid=4,
            seed_points=[[0.0, 0.0], [0.05, 0.04], [4.0, -4.0]]
        )
        @test any(p -> isapprox(p[1], 0.0; atol=1e-12) && isapprox(p[2], 0.0; atol=1e-12), seeded_points)
        @test count(p -> abs(p[1]) <= 0.1 && abs(p[2]) <= 0.1, seeded_points) == 1
        @test any(p -> isapprox(p[1], 2.0; atol=1e-12) && isapprox(p[2], -1.0; atol=1e-12), seeded_points)
        @test length(seeded_points) < 36

        # Test _is_true_period
        sys = henon_map()
        # A period-1 fixed point should not be "true period 2"
        a = 0.3
        x_star = (-0.7 + sqrt(0.49 + 4 * a)) / (2 * a)
        y_star = 0.3 * x_star
        fp = [x_star, y_star]
        step = x -> Array(sys.f(SVector{2}(x), [a]))
        @test DynamicsKit._is_true_period(step, fp, 1, 1e-8)
        @test !DynamicsKit._is_true_period(step, fp, 2, 1e-6)
    end

    @testset "Phase 2: Newton convergence is amplitude-aware" begin
        threshold = DynamicsKit._newton_convergence_threshold

        # Near the origin: absolute floor (max chooses tol).
        @test threshold([0.0, 0.0], 1e-10) == 1e-10
        @test threshold([0.5, 0.3], 1e-10) == 1e-10

        # Large amplitude: relative scaling kicks in (tol * norm(x) > tol).
        @test threshold([1e6, 0.0], 1e-10) ≈ 1e-10 * 1e6
        @test threshold([1e6, 0.0], 1e-10) > threshold([0.5, 0.3], 1e-10)

        # _newton_ad converges on a large-amplitude root that the absolute-only
        # rule would reject. F(x) = x .- target with target = [1e6, 1e6]; from a
        # nearby seed Newton lands exactly on the root in 1 iteration.
        target = [1e6, 1e6]
        F = x -> x .- target
        x_seed = target .+ [1e-2, 1e-2]
        x, converged = DynamicsKit._newton_ad(F, x_seed, 1e-10, 5)
        @test converged
        @test isapprox(x, target; rtol=1e-12)
    end

    @testset "The orbit search of a flow stops far outside the search box" begin
        largest = Ref(0.0)
        lorenz = ContinuousODE((du, u, p, t) -> begin
                largest[] = max(largest[], maximum(abs, u))
                du[1] = 10 * (u[2] - u[1])
                du[2] = u[1] * (p[1] - u[3]) - u[2]
                du[3] = u[1] * u[2] - 8 / 3 * u[3]
                nothing
            end, 3,
            PoincareSection((u, t, integrator) -> u[3] - 165; direction=:down, projection=[1, 2],
                            template=[0.0, 0.0, 165.0]),
            [:rho], "Lorenz"; tspan_hint=1.0, default_initial_state=[10.0, 10.0, 165.0])
        orbits = find_periodic_skeleton(lorenz, [2], 160.0; n_initial=5, search_min=[-30.0, -60.0],
                                        search_max=[30.0, 60.0], threaded=false)
        @test !isempty(orbits)
        @test largest[] < 1e6
    end

    @testset "The orbit search of a flow accepts a box without width" begin
        rossler = rossler_oscillator()
        params = [0.2, 0.2, 2.5]
        accurate = (; reltol=1e-11, abstol=1e-11)
        y, z = collect_poincare_points(rossler, params; crossings=1, transient=300, accurate...)[1]
        orbits = find_periodic_skeleton(rossler, [1], 2.5; params, param_index=3, n_initial=3, threaded=false,
                                        search_min=[y - 0.7, z], search_max=[y + 1.1, z], accurate...)
        @test length(orbits) == 1
    end

    @testset "Skeleton cache is reused only for the same inputs" begin
        henon = henon_map()
        rossler = rossler_oscillator()
        point = collect_poincare_points(rossler, [0.2, 0.2, 2.5]; crossings=1, transient=300)[1]
        flow_box = (; n_initial=2, search_min=point .- 0.5, search_max=point .+ 0.5)
        buck_box = (; n_initial=6, search_min=[5.0, 0.0], search_max=[20.0, 2.0])
        flow(b) = ContinuousODE((du, u, p, t) -> (rossler.f(du, u, p, t); du[3] += b - 0.2), 3, rossler.section,
            rossler.param_names, rossler.name; tspan_hint=rossler.tspan_hint,
            default_initial_state=rossler.default_initial_state)
        search(system, value; periods=[1], options...) =
            find_periodic_skeleton(system, periods, value; threaded=false, options...)
        a_values(a, b) = (; params=[a, b])
        flow_params = (; params=[0.2, 0.2, 2.5], param_index=3, flow_box...)
        buck_params = (; params=[20.0, 11.3, 22.0, 1.2], buck_box...)
        calls = [
            (henon, 1.2, a_values(1.2, 0.3)),
            (henon, 1.0, a_values(1.0, 0.3)),
            (henon, 1.0, a_values(1.0, 0.2)),
            (henon, 1.0, (; periods=[1, 2], a_values(1.0, 0.2)...)),
            (henon, 1.0, (; periods=[1, 2], search_max=[0.0, 3.0], a_values(1.0, 0.2)...)),
            (buck_voltage_mode(), 20.0, buck_params),
            (buck_voltage_mode(VL=3.0), 20.0, buck_params),
            (flow(0.2), 2.5, flow_params),
            (flow(0.21), 2.5, flow_params),
            (flow(0.21), 2.5, (; reltol=1e-9, flow_params...)),
            (flow(0.21), 2.5, (; reltol=1e-9, solver=select_ode_solver("auto"), flow_params...)),
        ]
        mktempdir() do dir
            file = joinpath(dir, "skeleton.jld2")
            for (system, value, options) in calls
                stored = search(system, value; cache_file=file, options...)
                @test !isempty(stored)
                @test isequal(stored, search(system, value; options...))

                remove_stored_orbits(file)
                @test isempty(search(system, value; cache_file=file, options...))
            end

            (system, value, options) = last(calls)
            inputs = DynamicsKit.JLD2.load(file, "inputs")
            DynamicsKit.JLD2.jldsave(file; results=Any[], inputs, metadata=Dict("libraryVersion" => "0.0.0"))
            @test !isempty(search(system, value; cache_file=file, options...))
            write(file, "damaged")
            @test !isempty(search(system, value; cache_file=file, options...))
        end
    end

    @testset "Each orbit is found once near a period doubling" begin
        # The period doubling of the period-1 orbit is at a = 3 (1 - b)^2 / 4 = 0.3675.
        for (a, periods) in ((0.3674, [1, 1]), (0.367499, [1, 1]), (0.36751, [1, 1, 2]), (0.368, [1, 1, 2]))
            orbits = find_periodic_skeleton(henon_map(), [1, 2], a; params=[a, 0.3])
            @test [orbit.period for orbit in orbits] == periods
        end

        henon, unit = henon_map(), 1e-5
        small = DiscreteMap((x, p) -> unit * henon.f(x / unit, p), 2, henon.param_names, "Small Hénon")
        orbits = find_periodic_skeleton(small, [1, 2], 0.4; params=[0.4, 0.3], search_min=fill(-2.5unit, 2),
                                        search_max=fill(2.5unit, 2))
        @test [orbit.period for orbit in orbits] == [1, 1, 2]

        rossler = rossler_oscillator()
        for (c, periods) in ((2.83, [1]), (2.84, [1, 2]))
            point = collect_poincare_points(rossler, [0.2, 0.2, c]; crossings=1, transient=300)[1]
            orbits = find_periodic_skeleton(rossler, [1, 2], c; params=[0.2, 0.2, c], param_index=3, n_initial=4,
                                            search_min=point .- 0.3, search_max=point .+ 0.3)
            @test [orbit.period for orbit in orbits] == periods
            @test last(orbits).stable
        end
    end

    @testset "Skeleton cache accepts any captured value" begin
        curve(shift) = ComputedCurve([0.1 * i + shift for i in 1:20])
        buffers = Vector{Vector{Float64}}(undef, 2)
        table = Any[1.0]
        push!(table, table)
        captured_values = [curve(0.0), curve(0.1), buffers, table, CaptureMode(1), CaptureMode(2), Float32, Float64,
                           Val(1), Val(2), sin, cos, Dict(:gain => 1.0), Dict(:gain => 2.0)]
        logistic(captured) = DiscreteMap((x, p) -> (captured; SVector(p[1] * x[1] * (1 - x[1]))), 1, [:r], "Logistic")
        mktempdir() do dir
            file = joinpath(dir, "skeleton.jld2")
            for captured in captured_values
                search() = find_periodic_skeleton(logistic(captured), [1], 2.8; threaded=false, cache_file=file)
                @test !isempty(search())
                remove_stored_orbits(file)
                @test isempty(search())
            end

            unused = joinpath(dir, "unused.jld2")
            orbits = @test_logs (:warn, r"cannot be recorded") match_mode=:any find_periodic_skeleton(
                logistic(OpaqueNumber()), [1], 2.8; threaded=false, cache_file=unused)
            @test !isempty(orbits)
            @test !isfile(unused)

            buffer = zeros(3)
            rossler = rossler_oscillator()
            buffered = ContinuousODE((du, u, p, t) -> (rossler.f(buffer, u, p, t); copyto!(du, buffer)), 3,
                rossler.section, rossler.param_names, rossler.name; tspan_hint=rossler.tspan_hint,
                default_initial_state=rossler.default_initial_state)
            point = collect_poincare_points(rossler, [0.2, 0.2, 2.5]; crossings=1, transient=300)[1]
            search_buffered() = find_periodic_skeleton(buffered, [1], 2.5; params=[0.2, 0.2, 2.5], param_index=3,
                n_initial=2, search_min=point .- 0.5, search_max=point .+ 0.5, threaded=false, cache_file=file)
            @test !isempty(search_buffered())
            remove_stored_orbits(file)
            @test isempty(search_buffered())
            @test isempty(search_buffered())
        end
    end
end
