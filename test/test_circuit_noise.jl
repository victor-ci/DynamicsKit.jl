using Random
using Statistics

@testset "Circuit noise" begin
    planar_section(level=0.0; direction=:up) = PoincareSection((u, t, integrator) -> u[2] - level; direction,
        projection=[1], template=[0.0, level], constant_normal=[0.0, 1.0])

    # Rotation with the angular speed p[5] and dr/dt = p[1] + p[2] r + p[3] r^2 + p[4] r^3. All systems share this
    # function, so that the solver is compiled only once.
    function planar_field(du, u, p, t)
        r = hypot(u[1], u[2])
        g = (p[1] + r * (p[2] + r * (p[3] + r * p[4]))) / r
        du[1] = g * u[1] - p[5] * u[2]
        du[2] = g * u[2] + p[5] * u[1]
        return nothing
    end
    planar(name="Circle"; section=planar_section(), tspan_hint=7.0, options...) = ContinuousODE(planar_field, 2, section,
        [:c0, :c1, :c2, :c3, :speed], name; tspan_hint, default_initial_state=[1.1, 0.0],
        default_params=[0.5, -0.5, 0.0, 0.0, 1.0], options...)
    circle = planar()
    attracting(rate) = [rate, -rate, 0.0, 0.0, 1.0]                   # dr/dt = -rate (r - 1)
    bistable = [2.25, -4.5, 2.75, -0.5, 1.0]                          # dr/dt = -(r - 1) (r - 1.5) (r - 3) / 2
    fold(rate, d) = [-rate * (1 - d^2), 2rate, -rate, 0.0, 1.0]       # stable orbit at 1 + d, unstable at 1 - d
    tsit5 = select_ode_solver("tsit5")
    loose = (reltol=1e-7, abstol=1e-7, solver=tsit5)

    @testset "filtered noise" begin
        density, bandwidth = 0.3, 0.5
        filtered(run=1) = DynamicsKit._FilteredNoise([CircuitNoise(1, density; bandwidth)], UInt64(1), run, 6.0)
        rms = density * sqrt(2π * bandwidth) / 2

        noise = filtered()
        times = 0:noise.spacing:200_000 * noise.spacing
        values = [DynamicsKit._noise_value(noise, 1, t) for t in times]
        @test std(values) ≈ rms rtol = 0.03
        lag = round(Int, 1 / (2π * bandwidth) / noise.spacing)
        @test cor(values[1:end-lag], values[1+lag:end]) ≈ exp(-lag * noise.spacing * 2π * bandwidth) atol = 0.02
        # The variance of the average over a long time gives the density at low frequencies.
        averages = [mean(block) for block in Iterators.partition(values[1:200_000], 2000)]
        @test var(averages) * 2 * 2000 * noise.spacing ≈ density^2 rtol = 0.4

        # The noise does not depend on where the returns begin and end.
        divided = filtered()
        passed = 0.0
        for duration in (0.013, 1.7, noise.spacing, 5.21)
            DynamicsKit._pass_time!(divided, duration)
            passed += duration
            @test DynamicsKit._noise_value(divided, 1, 0.4) ≈ DynamicsKit._noise_value(filtered(), 1, passed + 0.4)
        end

        restarted = [(source = filtered(run); DynamicsKit._pass_time!(source, 1.0);
            before = DynamicsKit._noise_value(source, 1, 0.0); DynamicsKit._restart!(source);
            (before, DynamicsKit._noise_value(source, 1, 0.0))) for run in 1:4000]
        @test std(last.(restarted)) ≈ rms rtol = 0.05
        @test abs(cor(first.(restarted), last.(restarted))) < 0.06

        # A return can end within rounding of a sample.
        for n in 1:250
            source = filtered()
            DynamicsKit._pass_time!(source, prevfloat(n * source.spacing))
            @test DynamicsKit._noise_value(source, 1, 0.0) ≈ values[n + 1] atol = 1e-9
        end

        sources = [CircuitNoise(1, density; bandwidth), CircuitNoise(1, density; bandwidth=2bandwidth),
            CircuitNoise(2, density; bandwidth)]
        first_values(seed) = reduce(hcat, map(1:4000) do run
            source = DynamicsKit._FilteredNoise(sources, UInt64(seed), run, 6.0)
            [DynamicsKit._noise_value(source, k, 0.0) for k in 1:3]
        end)
        first_seed, second_seed = first_values(1), first_values(2)
        @test maximum(abs, cor(first_seed') - I) < 0.06
        @test maximum(abs, diag(cor(first_seed', second_seed'))) < 0.06
    end

    @testset "scatter of a circular orbit" begin
        # Exact rms deviation of the radius at the section for noise on the first equation.
        function exact_scatter(rate, density, bandwidth)
            cutoff, decay = 2π * bandwidth, rate + im
            return density * sqrt(cutoff) / 2 *
                sqrt(real((1 / (decay + cutoff)) * (1 / (2decay) + 1 / (2rate))))
        end
        for (rate, bandwidth) in ((0.5, 0.02), (0.5, 0.16), (0.5, 1.6), (0.2, 1.6))
            result = noise_regime(circle, attracting(rate), CircuitNoise(1, 1e-3; bandwidth); cycles=6000, loose...)
            exact = exact_scatter(rate, 1e-3, bandwidth)
            @test result.regime === :periodic
            @test only(result.predicted_scatter) ≈ exact rtol = 3e-3
            @test only(result.scatter) ≈ exact rtol = 0.06
            @test result.exponent ≈ -2π * rate rtol = 1e-3
            @test only(result.orbit) ≈ 1 atol = 1e-5
            @test result.border_margin == Inf
        end
        sources = [CircuitNoise(1, 1e-3; bandwidth=0.16), CircuitNoise(1, 2e-3; bandwidth=1.6)]
        both = noise_regime(circle, attracting(0.5), sources; cycles=100, loose...)
        @test only(both.predicted_scatter) ≈
            hypot(exact_scatter(0.5, 1e-3, 0.16), exact_scatter(0.5, 2e-3, 1.6)) rtol = 3e-3
        other_seed = noise_regime(circle, attracting(0.5), sources; cycles=100, seed=2, loose...)
        @test other_seed.predicted_scatter == both.predicted_scatter
        @test other_seed.scatter != both.scatter
    end

    @testset "tangent vector under strong noise" begin
        params = [0.2, 0.2, 3.5]
        flow = DynamicsKit._noisy_system(rossler_oscillator(), (parameters=params,
            settings=DynamicsKit._ReturnSettings(tsit5, 1e-10, 1e-10, 0.5, 6.0)), [CircuitNoise(2, 0.5; bandwidth=1.6)],
            UInt64(1))
        start, direction = SVector(-3.0, 0.05), SVector(0.8, 0.6)
        # Every call starts from the same noise.
        follow(step, arguments...) = (copied = deepcopy(flow); step(copied, arguments..., 1))
        _, stretched = follow(DynamicsKit._noisy_tangent_step, start, direction)
        difference = (follow(DynamicsKit._noisy_step, start + 1e-5 * direction) -
            follow(DynamicsKit._noisy_step, start - 1e-5 * direction)) / 2e-5
        @test stretched ≈ difference rtol = 1e-4
    end

    @testset "duration of a return under strong noise" begin
        # The noise has no preferred direction, so the trajectory still turns with the mean angular speed 1.
        flow = DynamicsKit._noisy_system(circle, (parameters=attracting(0.5),
            settings=DynamicsKit._ReturnSettings(tsit5, 1e-7, 1e-7, 0.2π, 2π)),
            [CircuitNoise(k, 0.35; bandwidth=6.4) for k in 1:2], UInt64(1))
        elapsed() = flow.noise.first_index * flow.noise.spacing + flow.noise.start
        started, state = elapsed(), SVector(1.0)
        for cycle in 1:3000
            state = DynamicsKit._noisy_step(flow, state, cycle)
        end
        @test (elapsed() - started) / 3000 ≈ 2π rtol = 0.01
    end

    @testset "Rössler cycle against a fixed-step scheme" begin
        params = [0.2, 0.2, 3.5]
        density, bandwidth, step = 1e-3, 1.6, 0.02
        field(u) = SVector(-u[2] - u[3], u[1] + params[1] * u[2], params[2] + u[3] * (u[1] - params[3]))
        function fixed_step_returns(density, state, returns, rng)
            decay = exp(-π * bandwidth * step)
            rms = density * sqrt(2π * bandwidth) / 2
            force = rms * randn(rng)
            crossings = SVector{3, Float64}[]
            advance(force) = decay * force + sqrt(1 - decay^2) * rms * randn(rng)
            on_third(force) = SVector(0.0, 0.0, force)
            while length(crossings) < returns
                middle = advance(force)
                last_force = advance(middle)
                k1 = field(state) + on_third(force)
                k2 = field(state + step / 2 * k1) + on_third(middle)
                k3 = field(state + step / 2 * k2) + on_third(middle)
                k4 = field(state + step * k3) + on_third(last_force)
                next = state + step / 6 * (k1 + 2k2 + 2k3 + k4)
                if state[2] < 0 <= next[2]
                    slope, next_slope = step * k1, step * (field(next) + on_third(last_force))
                    path(s) = (1 + 2s) * (1 - s)^2 * state + s * (1 - s)^2 * slope +
                        s^2 * (3 - 2s) * next + s^2 * (s - 1) * next_slope
                    below, above = 0.0, 1.0
                    for _ in 1:40
                        s = (below + above) / 2
                        path(s)[2] < 0 ? (below = s) : (above = s)
                    end
                    push!(crossings, path(above))
                end
                state, force = next, last_force
            end
            return crossings
        end
        orbit = fixed_step_returns(0.0, SVector(1.0, 1.0, 1.0), 400, Xoshiro(1))[end-1:end]
        crossings = fixed_step_returns(density, last(orbit), 20_000, Xoshiro(2))
        reference = [sqrt(mean(abs2(crossings[i][k] - orbit[phase][k]) for i in phase:2:20_000))
                     for k in (1, 3), phase in 1:2]

        result = noise_regime(rossler_oscillator(), params, CircuitNoise(3, density; bandwidth); cycles=6000,
            solver=tsit5)
        same_order = abs(result.orbit[1, 1] - orbit[1][1]) < 0.1
        reference = same_order ? reference : reverse(reference; dims=2)
        @test result.noise_free.period == 2
        @test result.scatter ≈ reference rtol = 0.05
        @test result.predicted_scatter ≈ reference rtol = 0.05
        @test result.exponent ≈ log(result.noise_free.multiplier) / 2 rtol = 0.02
    end

    @testset "escape rate of a bistable oscillator" begin
        growth(r) = evalpoly(r, bistable[1:4])

        # With independent white noise of equal density on both equations, the radius is a one-dimensional diffusion. It is discretised
        # here, and the part beyond the unstable orbit at 1.5 is removed at every crossing.
        function exact_rate(density; cells=400, lowest=0.3, highest=3.6)
            diffusion, width = density^2 / 4, (highest - lowest) / cells
            radius = [lowest + width * (i - 0.5) for i in 1:cells]
            bernoulli(x) = abs(x) < 1e-9 ? 1.0 : x / expm1(x)
            generator = zeros(cells, cells)
            for i in 1:cells-1
                edge = lowest + width * i
                drift = (growth(edge) + diffusion / edge) * width / diffusion
                up, down = diffusion / width^2 * bernoulli(-drift), diffusion / width^2 * bernoulli(drift)
                generator[i+1, i] += up
                generator[i, i] -= up
                generator[i, i+1] += down
                generator[i+1, i+1] -= down
            end
            one_return = exp(2π * generator)
            one_return[radius .> 1.5, :] .= 0
            start = Float64.(eachindex(radius) .== argmin(abs.(radius .- 1)))
            return 1 / sum((I - one_return) \ start)
        end

        noise(bandwidth) = [CircuitNoise(k, 0.15; bandwidth) for k in 1:2]
        result = escape_rate(circle, bistable, noise(6.4); cycles=12_000, loose...)
        level = only(result.levels)
        @test level.rate ≈ exact_rate(0.15) rtol = 0.15
        @test level.escapes > 200

        # Fast noise makes the trajectory cross the section several times per turn.
        strong = escape_rate(circle, bistable, noise(6.4); factors=[0.1, 0.35 / 0.15], cycles=4_000, loose...)
        @test first(strong.levels).escapes == 0
        @test last(strong.levels).rate ≈ exact_rate(0.35) rtol = 0.15
        serial, threaded = (escape_rate(circle, bistable, noise(6.4); factors=[0.35 / 0.15], cycles=800, threaded, loose...)
                            for threaded in (false, true))
        @test serial.levels == threaded.levels
        acceptable = acceptable_noise(strong, 10)
        @test acceptable.factor == 0.1
        @test [source.density for source in acceptable.noise] ≈ [0.015, 0.015]
        outer = noise_regime(circle, bistable, CircuitNoise(1, 1e-3; bandwidth=1.6); initial_point=[3.2, 0.0], cycles=100,
            loose...)
        @test only(outer.orbit) ≈ 3 atol = 1e-5
    end

    @testset "slowly settling orbit" begin
        d, patience, core = 3e-4, 90_000, 1.5e-4
        settings = DynamicsKit._ReturnSettings(tsit5, 1e-8, 1e-8, 1e-6, 7.0)
        orbit = DynamicsKit._NoiseFreeOrbit(DynamicsKit._noise_free_step(circle, fold(0.1, d), settings),
            [SVector(1 + d)], SVector(1.0), core, patience,
            DynamicsKit._recurrence(core, patience, DynamicsKit._orbit_limits(settings).resolution), 1e6)
        @test all(DynamicsKit._settling_phase(orbit, SVector(1 + x * d)) == 1 for x in (-0.5, 0.0, 3.0))
        @test DynamicsKit._settling_phase(orbit, SVector(1 - 1.5d)) == 0

        noise = CircuitNoise(1, 1e-3; bandwidth=1.6)
        @test_throws "decay slowly" escape_rate(circle, attracting(0.01), noise; cycles=1600, loose...)
        @test_throws "smaller values of reltol" noise_regime(circle, attracting(0.5), noise; reltol=1e-5, solver=tsit5)
    end

    @testset "sections" begin
        # The returns of this orbit last 5.8 and 0.5 time units.
        uneven = noise_regime(planar(; section=planar_section(0.97; direction=:both)), attracting(0.5),
            CircuitNoise(1, 0.02; bandwidth=1.6); cycles=2000, loose...)
        @test uneven.regime === :periodic
        @test uneven.noise_free.period == 2

        # States displaced from this orbit do not lie on the section, because all coordinates are kept.
        rossler = rossler_oscillator()
        tilted = ContinuousODE(rossler.f, 3, PoincareSection((u, t, integrator) -> u[2] - 0.1u[1]; direction=:up,
            projection=[1, 2, 3]), rossler.param_names, "Tilted section"; tspan_hint=6.5,
            default_initial_state=[1.0, 1.0, 1.0], default_params=[0.2, 0.2, 3.5])
        result = noise_regime(tilted, [0.2, 0.2, 3.5], CircuitNoise(3, 1e-3; bandwidth=1.6); cycles=600, solver=tsit5)
        @test result.regime === :periodic
        @test result.noise_free.period == 2
        @test result.scatter ≈ result.predicted_scatter rtol = 0.15
    end

    @testset "Vilnius oscillator in a period-4 window" begin
        vilnius = vilnius_oscillator()
        params = [0.373019, 30.0, 0.2]
        weak = noise_regime(vilnius, params, CircuitNoise(2, 3e-3; bandwidth=1.6); cycles=2000)
        @test weak.regime === :periodic
        @test weak.noise_free.period == 4
        @test weak.scatter ≈ weak.predicted_scatter rtol = 0.1
        # The scatter of the diode voltage differs by several orders of magnitude between the orbit points.
        @test weak.scatter[2, :] ./ weak.predicted_scatter[2, :] ≈ ones(4) rtol = 0.15
        strong = noise_regime(vilnius, params, CircuitNoise(2, 0.6; bandwidth=1.6); cycles=300)
        @test strong.regime in (:intermittent, :chaotic, :irregular, :undetermined)
        @test strong.escapes > 0
        @test strong.away_fraction > 0
    end

    @testset "regimes without a periodic orbit" begin
        chaotic = noise_regime(rossler_oscillator(), [0.2, 0.2, 5.7], CircuitNoise(1, 1e-3; bandwidth=1.6); cycles=1500,
            solver=tsit5)
        @test chaotic.regime === :chaotic
        @test chaotic.exponent ≈ 0.42 atol = 0.06
        @test size(chaotic.orbit) == (2, 0)
        @test isnan(chaotic.away_fraction)
        @test noise_regime(circle, [0.0, -0.01, 0.0, 0.0, 1.0], CircuitNoise(1, 1e-3; bandwidth=1.6);
            loose...).regime === :steady_state
        # Beyond the unstable orbit at 1.5 this circuit runs away and never returns to the section.
        diverging = noise_regime(circle, [1.5, -2.5, 1.0, 0.0, 1.0], [CircuitNoise(k, 0.4; bandwidth=1.6) for k in 1:2];
            loose...)
        @test diverging.regime === :invalid_state
        @test diverging.escapes == 1
        @test isnan(only(diverging.scatter))
        @test_throws ArgumentError escape_rate(rossler_oscillator(), [0.2, 0.2, 5.7], CircuitNoise(1, 1e-3; bandwidth=1.6))
    end

    @testset "system without automatic differentiation" begin
        plain_field(du, u::AbstractVector{Float64}, p, t) = planar_field(du, u, p, t)
        plain = ContinuousODE(plain_field, 2, planar_section(), circle.param_names, "Circle without dual numbers";
            tspan_hint=7.0, default_initial_state=[1.1, 0.0], default_params=attracting(0.5))
        noise = CircuitNoise(1, 1e-3; bandwidth=1.6)
        with, without = (noise_regime(sys, attracting(0.5), noise; cycles=200, loose...) for sys in (circle, plain))
        @test without.exponent ≈ with.exponent rtol = 1e-4
        @test without.scatter ≈ with.scatter rtol = 1e-3
        @test without.predicted_scatter ≈ with.predicted_scatter rtol = 1e-3
    end

    @testset "circuits with time in seconds" begin
        slow = noise_regime(circle, attracting(0.5), CircuitNoise(1, 1e-3; bandwidth=1.6); cycles=200, loose...)
        for speed in (1e6, 1e9)
            fast = noise_regime(planar(; tspan_hint=7.0 / speed), speed .* attracting(0.5),
                CircuitNoise(1, 1e-3 * sqrt(speed); bandwidth=1.6speed); cycles=200, loose...)
            @test fast.exponent ≈ slow.exponent rtol = 1e-3
            @test fast.scatter ≈ slow.scatter rtol = 0.15    # different random numbers
            @test fast.predicted_scatter ≈ slow.predicted_scatter rtol = 1e-3
        end
    end

    @testset "input checks" begin
        noise = CircuitNoise(1, 1e-3; bandwidth=1.0)
        @test_throws ArgumentError CircuitNoise(0, 1e-3; bandwidth=1.0)
        @test_throws ArgumentError CircuitNoise(1, -1e-3; bandwidth=1.0)
        @test_throws ArgumentError CircuitNoise(1, NaN; bandwidth=1.0)
        @test_throws ArgumentError CircuitNoise(1, 1e-3; bandwidth=0.0)
        @test_throws ArgumentError CircuitNoise(1, 1e-3; bandwidth=Inf)
        @test_throws ArgumentError noise_regime(circle, attracting(0.5), CircuitNoise[])
        @test_throws "2 equations" noise_regime(circle, attracting(0.5), CircuitNoise(3, 1e-3; bandwidth=1.0))
        @test_throws "same equation and bandwidth twice" noise_regime(circle, attracting(0.5), [noise, noise])
        @test_throws MethodError noise_regime(circle, attracting(0.5), CycleNoise(:rate, 0.01))
        with_events = planar("Circle with an event";
            switching_events=[SwitchingEvent("border", (u, p) -> u[1] - 2)])
        @test_throws "switching events" noise_regime(with_events, attracting(0.5), noise)
        driven = ContinuousODE((du, u, p, t) -> (du[1] = -u[2] + 0.1 * sin(t); du[2] = u[1]; nothing), 2,
            planar_section(), [:rate], "Driven"; default_initial_state=[1.0, 0.0])
        @test_throws "depends on time" noise_regime(driven, [0.5], noise)
        blunt = PoincareSection((u, t, integrator) -> Float64(u[2]); direction=:up, projection=[1], template=[0.0, 0.0])
        @test_throws "Could not differentiate" noise_regime(planar(; section=blunt), attracting(0.5), noise; loose...)
        @test_throws "at least one random" escape_rate(circle, attracting(0.5), CircuitNoise(1, 0.0; bandwidth=1.0); loose...)
    end

    @testset "serialization" begin
        noise = [CircuitNoise(1, 1e-3; bandwidth=1.0), CircuitNoise(2, 2e-3; bandwidth=2.0)]
        same(a, b) = all(isequal(getfield(a, name), getfield(b, name)) for name in fieldnames(typeof(a))
            if !(name in (:noise, :noise_free, :config)))
        fields(sources) = [(source.equation, source.density, source.bandwidth) for source in sources]
        periodic = noise_regime(circle, attracting(0.5), noise; cycles=100, loose...)
        chaotic = noise_regime(rossler_oscillator(), [0.2, 0.2, 5.7], noise; cycles=20, solver=tsit5)
        for result in (periodic, chaotic)
            restored = deserialize_noise_regime_result(serialize_noise_regime_result(result))
            @test same(result, restored)
            @test fields(restored.noise) == fields(noise)
        end
        rates = escape_rate(circle, attracting(0.5), noise; cycles=160, loose...)
        restored = deserialize_escape_rate_result(serialize_escape_rate_result(rates))
        @test same(rates, restored)
        @test fields(restored.noise) == fields(noise)
        without_noise = merge(serialize_escape_rate_result(rates), Dict("noise" => []))
        @test_throws "no noise source" deserialize_escape_rate_result(without_noise)
    end
end
