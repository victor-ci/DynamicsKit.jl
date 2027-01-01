using Test
using DynamicsKit
using ForwardDiff
using LinearAlgebra
using StaticArrays

@testset "Switching map generator" begin

    # ── Helpers ──────────────────────────────────────────────────────────────

    # Finite-difference Jacobian for testing AD parity.
    function fd_jacobian(f, x; h=1e-6)
        n = length(x); y0 = f(x)
        m = length(y0)
        J = zeros(m, n)
        for j in 1:n
            xp = copy(collect(x)); xp[j] += h
            xm = copy(collect(x)); xm[j] -= h
            J[:, j] = (f(SVector{n}(xp)) - f(SVector{n}(xm))) / (2h)
        end
        J
    end
    function fd_jacobian_p(f, p; h=1e-6)
        n = length(p); y0 = f(p)
        m = length(y0)
        J = zeros(m, n)
        for j in 1:n
            pp = copy(p); pp[j] += h
            pm = copy(p); pm[j] -= h
            J[:, j] = (f(pp) - f(pm)) / (2h)
        end
        J
    end
    function affine_ref(x0::AbstractVector, A::AbstractMatrix, b::AbstractVector, tau)
        n = length(x0)
        M = [Matrix(A) collect(b); zeros(1, n) 0.0]
        return (exp(M * tau) * [collect(x0); 1.0])[1:n]
    end

    # ── Analytic affine-flow fixtures ─────────────────────────────────────────

    @testset "_affine_flow_nd — augmented exponential fixtures" begin
        @test DynamicsKit._sw_one_norm(SMatrix{1,1}(big"1e400")) isa BigFloat
        fixtures = (
            (
                SMatrix{3,3}(-1.0, 0.0, 0.0, 2.0, -2.0, 0.0, 0.0, 3.0, -3.0),
                SVector(0.1, 0.2, 0.3),
                SVector(1.0, -0.5, 0.25),
                0.7,
            ),
            (
                SMatrix{4,4}(0.0, 0.0, 0.0, 0.0,
                             1.0, 0.0, 0.0, 0.0,
                             0.0, 1.0, 0.0, 0.0,
                             0.0, 0.0, 1.0, 0.0),
                SVector(0.0, 0.1, -0.2, 0.3),
                SVector(1.0, 2.0, 3.0, 4.0),
                0.125,
            ),
            (
                SMatrix{6,6}(-0.2, -1.0, 0.0, 0.0, 0.0, 0.0,
                              1.0, -0.2, 0.0, 0.0, 0.0, 0.0,
                              0.0, 0.0, -0.5, 0.0, 0.0, 0.0,
                              0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
                              0.0, 0.0, 0.0, 1.0, -1.0, 0.0,
                              0.0, 0.0, 0.0, 0.0, 1.0, -1.0),
                SVector(0.3, -0.1, 0.2, 0.0, 0.4, -0.2),
                SVector(1.0, 0.0, -1.0, 0.5, -0.5, 0.25),
                0.4,
            ),
        )
        for (A, b, x0, tau) in fixtures
            y = DynamicsKit._affine_flow_nd(x0, A, b, tau)
            ref = affine_ref(x0, A, b, tau)
            @test isapprox(collect(y), ref; atol=2e-13, rtol=2e-13)
            J_ad = ForwardDiff.jacobian(x -> collect(DynamicsKit._affine_flow_nd(SVector{length(x0)}(x), A, b, tau)), collect(x0))
            J_ref = Matrix(exp(Matrix(A) * tau))
            @test isapprox(J_ad, J_ref; atol=2e-12, rtol=2e-12)
        end
    end

    @testset "_sw_matrix_exp — SMatrix/AbstractMatrix backend parity" begin
        # Locks in the docstring's claim that the SMatrix and AbstractMatrix
        # `_sw_matrix_exp` methods share one algorithmic core
        # (`_sw_matrix_exp_pade13`/`_sw_matrix_exp_scale`) and therefore agree
        # to floating-point precision, across sizes, both scaling-and-squaring
        # regimes (s=0 and s>0), and `ForwardDiff.Dual` element types (used
        # elsewhere in the library for AD Jacobians of switching maps).
        theta13 = 5.371920351148152
        raw_fixtures = (
            SMatrix{1,1}(-2.0),
            SMatrix{3,3}(-1.0, 0.0, 0.0, 2.0, -2.0, 0.0, 0.0, 3.0, -3.0),
            SMatrix{4,4}(0.0, 0.0, 0.0, 0.0,
                         1.0, 0.0, 0.0, 0.0,
                         0.0, 1.0, 0.0, 0.0,
                         0.0, 0.0, 1.0, 0.0),
            SMatrix{6,6}(-0.2, -1.0, 0.0, 0.0, 0.0, 0.0,
                          1.0, -0.2, 0.0, 0.0, 0.0, 0.0,
                          0.0, 0.0, -0.5, 0.0, 0.0, 0.0,
                          0.0, 0.0, 0.0, -1.0, 0.0, 0.0,
                          0.0, 0.0, 0.0, 1.0, -1.0, 0.0,
                          0.0, 0.0, 0.0, 0.0, 1.0, -1.0),
        )
        saw_s0 = false
        saw_spos = false
        for A0 in raw_fixtures
            for scale in (1.0, 20.0)  # scale=1 -> s=0 regime; scale=20 -> s>0 regime
                A = A0 .* scale
                s_positive = DynamicsKit._sw_one_norm(A) > theta13
                s_positive ? (saw_spos = true) : (saw_s0 = true)

                E_static = DynamicsKit._sw_matrix_exp(A)
                E_heap = DynamicsKit._sw_matrix_exp(Matrix(A))
                @test isapprox(collect(E_static), E_heap; atol=1e-10, rtol=1e-10)

                # ForwardDiff.Dual element type (the AD path used for switching-map
                # Jacobians elsewhere): confirm both backends still agree once
                # elements carry a derivative, not just for plain Float64.
                Adual = ForwardDiff.Dual.(A, 1.0)
                E_static_dual = DynamicsKit._sw_matrix_exp(Adual)
                E_heap_dual = DynamicsKit._sw_matrix_exp(Matrix(Adual))
                @test isapprox(ForwardDiff.value.(collect(E_static_dual)),
                              ForwardDiff.value.(E_heap_dual); atol=1e-10, rtol=1e-10)
                @test isapprox(ForwardDiff.partials.(collect(E_static_dual), 1),
                              ForwardDiff.partials.(E_heap_dual, 1); atol=1e-8, rtol=1e-8)
            end
        end
        # Sanity: the scale choices above actually exercised both branches of
        # the scaling-and-squaring algorithm, not just s=0 for every fixture.
        @test saw_s0
        @test saw_spos
    end

    @testset "_affine_flow_2d — over-damped (diagonal A)" begin
        # A = diag(-1, -2), b = [1, 2]
        # Equilibrium: xeq = -A⁻¹ b = [1, 1]
        # x(τ) = [e^{-τ}(x₀₁-1)+1,  e^{-2τ}(x₀₂-1)+1]
        A   = SMatrix{2,2}(-1.0, 0.0, 0.0, -2.0)
        b   = SVector(1.0, 2.0)
        x0  = SVector(2.0, 3.0)
        tau = 0.5
        x   = DynamicsKit._affine_flow_2d(x0, A, b, tau)
        @test isapprox(x[1], exp(-0.5) + 1;           atol=1e-12)
        @test isapprox(x[2], 2*exp(-1.0) + 1;         atol=1e-12)
        # Zero duration: identity.
        x_zero = DynamicsKit._affine_flow_2d(x0, A, b, 0.0)
        @test isapprox(x_zero[1], x0[1]; atol=1e-12)
        @test isapprox(x_zero[2], x0[2]; atol=1e-12)
    end

    @testset "_affine_flow_2d — under-damped (pure rotation)" begin
        # A = [[0,1],[-1,0]], b = 0  →  exp(At) = [[cos t, sin t],[-sin t, cos t]]
        A   = SMatrix{2,2}(0.0, -1.0, 1.0, 0.0)   # col-major: M[2,1]=-1, M[1,2]=1
        b   = SVector(0.0, 0.0)
        x0  = SVector(1.0, 0.0)
        tau = π/2
        x   = DynamicsKit._affine_flow_2d(x0, A, b, tau)
        @test isapprox(x[1],  0.0; atol=1e-12)
        @test isapprox(x[2], -1.0; atol=1e-12)
        # Full rotation: back to start.
        x_full = DynamicsKit._affine_flow_2d(x0, A, b, 2π)
        @test isapprox(x_full[1], 1.0; atol=1e-10)
        @test isapprox(x_full[2], 0.0; atol=1e-10)
    end

    @testset "_affine_flow_2d — critically damped (Jordan block)" begin
        # A = [[-1,1],[0,-1]] (double eigenvalue -1, Jordan block), b = 0
        # exp(At) = e^{-t}·[[1,t],[0,1]]
        # x(τ) = e^{-τ}·[x₁+τ·x₂, x₂]
        A   = SMatrix{2,2}(-1.0, 0.0, 1.0, -1.0)   # col-major: col1=[-1,0], col2=[1,-1]
        b   = SVector(0.0, 0.0)
        x0  = SVector(1.0, 1.0)
        tau = 1.0
        x   = DynamicsKit._affine_flow_2d(x0, A, b, tau)
        @test isapprox(x[1], 2*exp(-1.0); atol=1e-12)
        @test isapprox(x[2],   exp(-1.0); atol=1e-12)
    end

    @testset "_affine_flow_2d — singular A (boost ON pattern)" begin
        # A = [[-α,0],[0,0]], b = [0,β]  →  x(t) = [x₁·e^{-αt}, x₂+βt]
        alpha = 2.0; beta = 3.0
        A   = SMatrix{2,2}(-alpha, 0.0, 0.0, 0.0)
        b   = SVector(0.0, beta)
        x0  = SVector(1.0, 0.0)
        tau = 0.5
        x   = DynamicsKit._affine_flow_2d(x0, A, b, tau)
        @test isapprox(x[1], exp(-alpha*tau);      atol=1e-12)
        @test isapprox(x[2], beta*tau;             atol=1e-12)
        # Larger tau.
        x2  = DynamicsKit._affine_flow_2d(x0, A, b, 1.0)
        @test isapprox(x2[1], exp(-alpha);         atol=1e-12)
        @test isapprox(x2[2], beta;                atol=1e-12)
    end

    @testset "_affine_flow_2d — nilpotent singular A" begin
        # A² = 0, so exp(Aτ) = I + Aτ and
        # ∫exp(As)b ds = τb + τ²Ab/2.
        A   = SMatrix{2,2}(0.0, 0.0, 1.0, 0.0)
        b   = SVector(0.0, 1.0)
        x0  = SVector(1.0, 0.0)
        tau = 2.0
        x   = DynamicsKit._affine_flow_2d(x0, A, b, tau)
        expected = x0 + tau * (A * x0 + b) + (tau^2 / 2) * (A * b)
        @test isapprox(x, expected; atol=1e-12)
        @test all(isfinite, x)
    end

    # ── Parity: generated map vs hand-coded map ───────────────────────────────

    @testset "Buck parity — generated vs hand-coded" begin
        sys_hand = buck_converter()
        sys_gen  = switching_map(buck_converter_description())
        @test sys_gen.dim         == 2
        @test sys_gen.param_names == [:Iref, :Ein]
        @test sys_gen.name        == "Buck Converter"
        @test [event.name for event in switching_events(sys_gen)] ==
              [event.name for event in switching_events(sys_hand)]

        # Grid of (x, p) covering normal operation (tn ∈ (0, T)) and the
        # tn ≥ T rail (comparator never trips → full ON period), V ≥ Ein
        # (likewise) and I > Iref (the switch stays open).
        L = 2.2e-6; T = 1/0.5e6
        normal_cases = [
            (SVector(5.0, 0.5), [0.8, 10.0]),   # tn ≈ 1.3e-7 << T
            (SVector(3.0, 0.8), [0.8, 10.0]),   # tn = 0 (I = Iref)
            (SVector(8.0, 0.2), [0.8, 10.0]),   # tn ≈ 6.6e-7
            (SVector(4.0, 0.3), [0.7, 10.0]),   # different p
            (SVector(6.0, 0.7), [0.9,  9.0]),   # different p
            (SVector(5.0, 0.5), [1.0, 12.0]),
        ]
        # tn ≥ T rail: switch never trips within the period.
        sat_cases = [
            (SVector(9.9, 0.1), [0.8, 10.0]),   # tn ≈ 1.5e-5 >> T
            (SVector(9.5, 0.1), [0.8, 10.0]),   # tn = L*0.7/0.5 = 3.1e-6 > T
        ]
        other_cases = [(SVector(V, I), [0.8, 10.0]) for V in (5.0, 10.0, 10.5) for I in (0.5, 0.8, 1.2)]

        for (x, p) in [normal_cases; sat_cases; other_cases]
            x_hand = sys_hand.f(x, p)
            x_gen  = sys_gen.f(x, p)
            @test all(isfinite.(x_gen))
            @test maximum(abs.(x_gen .- x_hand)) < 1e-10   # algebraic parity (floating-point rounding only)
        end

        # A negative raw ON duration skips the mode and must not apply its
        # comparator boundary override.
        x_above = SVector(5.0, 1.0)
        p_above = [0.5, 10.0]
        generated = sys_gen.f(x_above, p_above)
        desc = buck_converter_description()
        off_mode = desc.modes[2]
        expected = DynamicsKit._affine_flow_2d(
            x_above,
            SMatrix{2,2}(DynamicsKit._sw_A(off_mode.A_fn, p_above)),
            SVector{2}(DynamicsKit._sw_b(off_mode.b_fn, p_above)),
            T,
        )
        @test isapprox(generated, expected; atol=1e-12)
    end

    @testset "Boost parity — generated vs hand-coded (incl. t_on = 0 and T rails)" begin
        sys_hand = boost_converter()
        sys_gen  = switching_map(boost_converter_description())
        @test sys_gen.dim         == 2
        @test sys_gen.param_names == [:Iref, :E, :R, :Sc]
        @test sys_gen.name        == "Boost (peak-current)"
        @test length(switching_events(sys_gen)) == 2

        L = 1e-3; T = 100e-6
        # Normal operation.
        normal_cases = [
            (SVector(15.0, 0.9), [1.2, 10.0, 20.0, 0.0]),
            (SVector(12.0, 1.5), [2.0, 10.0, 20.0, 0.0]),
            (SVector(18.0, 0.5), [1.5, 12.0, 15.0, 0.5]),
        ]
        # t_on = 0 rail: I ≥ Iref → unclamped t_on ≤ 0.
        ton0_cases = [
            (SVector(15.0, 2.0), [1.5, 10.0, 20.0, 0.0]),   # I=2.0 > Iref=1.5
            (SVector(15.0, 1.5), [1.5, 10.0, 20.0, 0.0]),   # I = Iref exactly
        ]
        # t_on = T rail: (Iref-I)/(E/L+Sc) ≥ T → never trips.
        tonT_cases = [
            (SVector(15.0, 0.0), [1.2, 10.0, 20.0, 0.0]),   # t_on_raw = 1.2/10000 = 1.2e-4 > T
        ]

        max_delta = 0.0
        for (x, p) in [normal_cases; ton0_cases; tonT_cases]
            x_hand = sys_hand.f(x, p)
            x_gen  = sys_gen.f(x, p)
            @test all(isfinite.(x_gen))
            delta = maximum(abs.(x_gen .- x_hand))
            max_delta = max(max_delta, delta)
            @test delta < 1e-10
        end
        @test max_delta < 1e-10

        # Shortened parameter vector: E, R, Sc fall back to defaults (same as boost_converter).
        x_s = SVector(15.0, 0.9)
        p1  = [1.2]
        @test isapprox(sys_gen.f(x_s, p1), sys_hand.f(x_s, p1); atol=1e-10)
    end

    @testset "clock period as a parameter" begin
        cases = (
            (T -> boost_converter(; T=T), boost_converter(clock_parameter=true),
                SVector(15.0, 0.9), [1.2, 10.0, 20.0, 0.0], 100e-6),
            (T -> switching_map(boost_converter_description(; T=T)),
                switching_map(boost_converter_description(clock_parameter=true)),
                SVector(15.0, 0.9), [1.2, 10.0, 20.0, 0.0], 100e-6),
            (T -> switching_map(buck_converter_description(; T=T)),
                switching_map(buck_converter_description(clock_parameter=true)),
                SVector(5.0, 0.5), [0.8, 10.0], 2e-6),
        )
        for (fixed, variable, x, p, nominal) in cases
            @test last(variable.param_names) == :T
            @test variable.param_names[1:end-1] == fixed(nominal).param_names
            @test variable.f(x, p) == fixed(nominal).f(x, p)
            for T in (0.5 * nominal, 1.3 * nominal)
                @test variable.f(x, [p; T]) == fixed(T).f(x, p)
                for border in switching_events(fixed(T))
                    same = only(filter(event -> event.name == border.name, switching_events(variable)))
                    @test same.guard(x, [p; T]) == border.guard(x, p)
                end
            end
        end
    end

    @testset "buck comparator blanking" begin
        x, p, T = SVector(5.0, 0.5), [0.8, 10.0], 2e-6
        plain = buck_converter_description()
        flow(mode, state, tau) = DynamicsKit._affine_flow_nd(state, mode.A_fn, SVector{2}(DynamicsKit._sw_b(mode.b_fn, p)), tau)
        on(state, tau) = flow(plain.modes[1], state, tau)
        off(state, tau) = flow(plain.modes[2], state, tau)
        blanked(time) = switching_map(buck_converter_description(blanking=time))

        # The comparator would trip after 0.13 µs, so 0.3 µs of blanking sets the on-time.
        @test blanked(3e-7).f(x, p) ≈ off(on(x, 3e-7), T - 3e-7)
        # A current that starts above the reference still rises until the blanking ends.
        above = SVector(5.0, 1.0)
        @test blanked(3e-7).f(above, p) ≈ off(on(above, 3e-7), T - 3e-7)
        # Blanking that ends before the comparator trips leaves the peak current at the reference.
        after = on(x, 5e-8)
        rest = 2.2e-6 * (p[1] - after[2]) / (p[2] - after[1])
        @test blanked(5e-8).f(x, p) ≈ off(SVector(on(after, rest)[1], p[1]), T - 5e-8 - rest)
        @test blanked(5e-8).f(x, p) ≈ switching_map(plain).f(x, p) rtol = 1e-3

        lower, upper = map(("switch-time-lower-border", "switch-time-period-border")) do name
            only(filter(event -> event.name == name, switching_events(blanked(5e-8)))).guard
        end
        @test lower(x, p) ≈ rest
        @test upper(x, p) ≈ 5e-8 + rest - T
        @test lower(above, p) < 0
        # A clock period shorter than the blanking keeps the switch closed for the whole cycle.
        short = switching_map(buck_converter_description(blanking=3e-7, clock_parameter=true))
        full_on = only(filter(event -> event.name == "switch-time-period-border", switching_events(short))).guard
        @test full_on(above, [p; 2e-7]) > 0
        @test short.f(above, [p; 2e-7]) ≈ on(above, 2e-7)
        @test_throws ArgumentError buck_converter_description(blanking=2e-6)
        @test_throws ArgumentError buck_converter_description(blanking=-1e-9)
    end

    # ── ForwardDiff Jacobian parity ───────────────────────────────────────────

    @testset "ForwardDiff Jacobian — buck (state and parameter)" begin
        desc = buck_converter_description()
        sys_gen  = switching_map(desc)
        sys_hand = buck_converter()

        x0 = SVector(5.0, 0.5)
        p0 = [0.8, 10.0]   # tn ≈ 3.3e-8 << T = 2e-6: well inside normal operation

        # State Jacobian: AD vs legacy map AD.
        Jx_gen  = ForwardDiff.jacobian(x -> sys_gen.f(x, p0),  x0)
        Jx_hand = ForwardDiff.jacobian(x -> sys_hand.f(x, p0), x0)
        @test isapprox(Jx_gen, Jx_hand; atol=1e-8)

        # State Jacobian: AD vs finite difference.
        Jx_fd = fd_jacobian(x -> sys_gen.f(x, p0), x0)
        @test isapprox(Jx_gen, Jx_fd; atol=1e-5)

        # Parameter Jacobian: AD vs legacy map AD.
        Jp_gen  = ForwardDiff.jacobian(p -> sys_gen.f(x0, p),  p0)
        Jp_hand = ForwardDiff.jacobian(p -> sys_hand.f(x0, p), p0)
        @test isapprox(Jp_gen, Jp_hand; atol=1e-8)
    end

    @testset "ForwardDiff Jacobian — boost (state and parameter)" begin
        desc = boost_converter_description()
        sys_gen  = switching_map(desc)
        sys_hand = boost_converter()

        x0 = SVector(15.0, 0.9)
        p0 = [1.2, 10.0, 20.0, 0.0]   # normal operation: 0 < t_on < T

        Jx_gen  = ForwardDiff.jacobian(x -> sys_gen.f(x, p0),  x0)
        Jx_hand = ForwardDiff.jacobian(x -> sys_hand.f(x, p0), x0)
        @test isapprox(Jx_gen, Jx_hand; atol=1e-8)

        Jp_gen  = ForwardDiff.jacobian(p -> sys_gen.f(x0, p),  p0)
        Jp_hand = ForwardDiff.jacobian(p -> sys_hand.f(x0, p), p0)
        @test isapprox(Jp_gen, Jp_hand; atol=1e-8)
    end

    # ── Multi-mode custom fixture ─────────────────────────────────────────────

    @testset "Custom two-mode affine circuit — analytic parity" begin
        # Diagonal A in each mode; equilibria known; exact solution computable.
        # Mode 1 (ON): A1 = diag(-1,-2), b1=[1,2], xeq1=[1,1]; runs for tau1=0.3
        # Mode 2 (OFF): A2 = diag(-2,-1), b2=[2,1], xeq2=[1,1]; runs for T-tau1
        A1 = SMatrix{2,2}(-1.0, 0.0, 0.0, -2.0)
        b1 = SVector(1.0, 2.0)
        A2 = SMatrix{2,2}(-2.0, 0.0, 0.0, -1.0)
        b2 = SVector(2.0, 1.0)
        T  = 0.5
        tau1_fixed = 0.3
        tau2 = T - tau1_fixed

        # Expected: apply mode1 then mode2 explicitly.
        x0 = SVector(2.0, 3.0)
        x_mid  = DynamicsKit._affine_flow_2d(x0, A1, b1, tau1_fixed)
        x_exact = DynamicsKit._affine_flow_2d(x_mid, A2, b2, tau2)

        mode1 = AffineModeSpec(A1, b1; duration=(x, p) -> tau1_fixed)
        mode2 = AffineModeSpec(A2, b2)
        desc  = SwitchingCircuitDescription((mode1, mode2), T;
                                            param_names=Symbol[], name="Test")
        sys   = switching_map(desc)
        x_gen = sys.f(x0, [])

        @test isapprox(x_gen[1], x_exact[1]; atol=1e-12)
        @test isapprox(x_gen[2], x_exact[2]; atol=1e-12)
    end

    # ── Damping-regime coverage ───────────────────────────────────────────────

    @testset "Under-damped boost OFF flow" begin
        # Default boost params are underdamped; check OFF flow directly.
        R=20.0; L=1e-3; C=12e-6; E=10.0
        A   = SMatrix{2,2}(-1/(R*C), -1/L, 1/C, 0.0)
        b   = SVector(0.0, E/L)
        x0  = SVector(15.0, 0.5)
        tau = 60e-6
        x   = DynamicsKit._affine_flow_2d(x0, A, b, tau)
        @test all(isfinite.(x))
        # Verify via boost helper (same computation, different code path).
        v2, i2 = DynamicsKit._boost_off_flow(x0[1], x0[2], tau, E, E/R, R, L, C)
        @test isapprox(x[1], v2; atol=1e-10)
        @test isapprox(x[2], i2; atol=1e-10)
    end

    # ── Invalid descriptions ──────────────────────────────────────────────────

    @testset "Invalid period throws ArgumentError" begin
        A = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b = SVector(0.0, 0.0)
        x = SVector(1.0, 0.0)

        for bad_T in [-1.0, 0.0, NaN, -Inf]
            sys = switching_map(SwitchingCircuitDescription(
                (AffineModeSpec(A, b),), bad_T))
            @test_throws ArgumentError sys.f(x, [])
        end
    end

    @testset "NaN from duration_fn throws ArgumentError" begin
        A = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b = SVector(0.0, 0.0)
        x = SVector(1.0, 0.0)
        nan_dur = (x, p) -> NaN

        sys = switching_map(SwitchingCircuitDescription(
            (AffineModeSpec(A, b; duration=nan_dur), AffineModeSpec(A, b)), 1.0))
        @test_throws ArgumentError sys.f(x, [])
    end

    @testset "Intermediate mode with nothing duration throws at construction" begin
        A = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b = SVector(0.0, 0.0)
        @test_throws ArgumentError switching_map(SwitchingCircuitDescription(
            (AffineModeSpec(A, b),  # nothing duration but NOT the final mode
             AffineModeSpec(A, b)), 1.0))
    end

    @testset "Final mode with a duration throws at construction" begin
        A = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b = SVector(0.0, 0.0)
        @test_throws ArgumentError switching_map(SwitchingCircuitDescription(
            (AffineModeSpec(A, b; duration=(x, p) -> 0.5),), 1.0))
    end

    @testset "Empty modes throws at construction" begin
        @test_throws ArgumentError switching_map(
            SwitchingCircuitDescription((), 1.0))
    end

    @testset "Description rejects non-mode elements" begin
        A = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b = SVector(0.0, 0.0)
        @test_throws ArgumentError SwitchingCircuitDescription(
            (AffineModeSpec(A, b), "not a mode"), 1.0)
    end

    @testset "Description dimension inference errors are explicit" begin
        A_fn = p -> SMatrix{2,2}(-one(p[1]), zero(p[1]), zero(p[1]), -2 * one(p[1]))
        b_fn = p -> SVector(zero(p[1]), p[1])
        @test_throws ArgumentError SwitchingCircuitDescription(
            (AffineModeSpec(A_fn, b_fn),), 1.0)

        desc = SwitchingCircuitDescription(
            (AffineModeSpec(A_fn, b_fn),), 1.0;
            state_dim=2, param_names=[:a])
        @test desc.state_dim == 2
        @test switching_map(desc).dim == 2

        A2 = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b2 = SVector(0.0, 0.0)
        A3 = SMatrix{3,3}(-1.0, 0.0, 0.0,
                          0.0, -1.0, 0.0,
                          0.0, 0.0, -1.0)
        b3 = SVector(0.0, 0.0, 0.0)
        @test_throws ArgumentError SwitchingCircuitDescription(
            (AffineModeSpec(A2, b2; duration=(x, p) -> 0.5), AffineModeSpec(A3, b3)), 1.0)
    end

    # ── Public API surface ────────────────────────────────────────────────────

    @testset "Exported symbols present" begin
        for sym in [:AffineModeSpec, :SwitchingCircuitDescription,
                    :switching_map,
                    :buck_converter_description, :boost_converter_description,
                    :cuk_converter, :sepic_converter,
                    :cuk_converter_description, :sepic_converter_description]
            @test sym in names(DynamicsKit)
        end
    end

    @testset "buck_converter_description returns SwitchingCircuitDescription" begin
        d = buck_converter_description()
        @test d isa SwitchingCircuitDescription
        @test d.param_names == [:Iref, :Ein]
        @test d.name == "Buck Converter"
        @test length(d.modes) == 2

        d2 = buck_converter_description(L=1e-6, T=1e-6)
        @test d2 isa SwitchingCircuitDescription
        @test_throws ArgumentError buck_converter_description(L=-1.0)
    end

    @testset "boost_converter_description returns SwitchingCircuitDescription" begin
        d = boost_converter_description()
        @test d isa SwitchingCircuitDescription
        @test d.param_names == [:Iref, :E, :R, :Sc]
        @test d.name == "Boost (peak-current)"
        @test length(d.modes) == 2

        @test_throws ArgumentError boost_converter_description(L=-1.0)
        @test_throws ArgumentError boost_converter_description(C=0.0)
    end

    @testset "Cuk and SEPIC descriptions return 4-D generated maps" begin
        for (desc, sys, name, seed, params) in (
            (cuk_converter_description(), cuk_converter(), "Cuk (peak-current)",
             SVector(16.0, 1.5, 32.0, 1.8), [3.5, 15.0, 10.0]),
            (sepic_converter_description(), sepic_converter(), "SEPIC (peak-current)",
             SVector(22.0, 1.9, 26.0, 1.4), [5.25, 24.0, 10.0]),
        )
            @test desc isa SwitchingCircuitDescription
            @test desc.state_dim == 4
            @test desc.param_names == [:Iref, :Vin, :R]
            @test sys.dim == 4
            @test sys.name == name
            @test sys.param_names == [:Iref, :Vin, :R]
            @test length(switching_events(sys)) == 2
            y = sys.f(seed, params)
            @test length(y) == 4
            @test all(isfinite.(y))
            Jx = ForwardDiff.jacobian(x -> collect(sys.f(SVector{4}(x), params)), collect(seed))
            @test size(Jx) == (4, 4)
            @test all(isfinite, Jx)
            @test sys.f(seed, [params[1]]) == sys.f(seed, params)
        end
        @test_throws ArgumentError cuk_converter_description(L1=-1.0)
        @test_throws ArgumentError sepic_converter_description(C1=0.0)
    end

    @testset "The affine flow is type-stable and does not allocate" begin
        A, b, x = SMatrix{2, 2}(-1.0, 0.5, 2.0, -3.0), SVector(1.0, 0.0), SVector(0.2, 0.1)
        flow = DynamicsKit._affine_flow_nd
        @test (@inferred flow(x, A, b, 0.1)) isa SVector{2, Float64}
        @inferred flow(x, A, b, ForwardDiff.Dual(0.1, 1.0))
        allocations(x, A, b) = @allocated flow(x, A, b, 0.1)
        allocations(x, A, b)
        @test allocations(x, A, b) == 0
    end

    @testset "higher derivatives through the switching time" begin
        # Reference: BigFloat map with the switching time solved by Newton's method, and central differences.
        function reference_map(desc, x0, p)
            on, off = desc.modes
            T = big(DynamicsKit._sw_period(desc.period, p))
            matrices(mode) = (big.(Matrix(DynamicsKit._sw_A(mode.A_fn, p))),
                              big.(Vector(DynamicsKit._sw_b(mode.b_fn, p))))
            function flow(x, (A, b), t)
                M = [A b; zeros(BigFloat, 1, length(x) + 1)] * t
                term = total = [x; big(1.0)]
                for k in 1:80
                    term = M * term / k
                    total += term
                end
                return total[1:length(x)]
            end
            A, b = matrices(on)
            t = big(Float64(on.duration_fn(SVector{4}(Float64.(x0)), p)))
            for _ in 1:8
                y = flow(x0, (A, b), t)
                rate = A * y + b
                t -= (y[2] + y[4] - big(p[1])) / (rate[2] + rate[4])
            end
            return flow(flow(x0, (A, b), t), matrices(off), T - t)
        end

        setprecision(BigFloat, 256) do
            h = big"1e-12"
            for (desc, start, p) in (
                (cuk_converter_description(), [18.0, 1.8, 33.0, 2.2], [3.9, 20.0, 10.0]),
                (sepic_converter_description(), [22.0, 1.9, 26.0, 1.4], [5.25, 24.0, 10.0]),
            )
                v = normalize([1.0, 2.0, 3.0, 4.0])
                G = x -> collect(switching_map(desc).f(SVector{4}(x), p))
                x0 = foldl((x, _) -> G(x), 1:4000; init=start)
                period = DynamicsKit._sw_period(desc.period, p)
                @test 0 < first(desc.modes).duration_fn(SVector{4}(x0), p) < period
                g(k) = reference_map(desc, big.(x0) .+ k * h .* big.(v), p)
                second = Float64.((g(1) - 2g(0) + g(-1)) / h^2)
                third = Float64.((g(2) - 2g(1) + 2g(-1) - g(-2)) / (2h^3))
                @test DynamicsKit._ad_second_directional(G, x0, v, v) ≈ second rtol=1e-10
                @test DynamicsKit._ad_third_directional(G, x0, v, v, v) ≈ third rtol=1e-10
            end
        end
    end

    @testset "Cuk and SEPIC lose period 1 in a period doubling at the published reference currents" begin
        # Cuk: https://doi.org/10.5120/8735-2810, SEPIC: https://doi.org/10.1109/ICIT.2002.1189317
        for (sys, published, Vin, start) in (
            (cuk_converter(), 4.0, 20.0, SVector(18.0, 1.8, 33.0, 2.2)),
            (sepic_converter(), 5.25, 24.0, SVector(24.0, 3.0, 0.0, 3.0)),
        )
            below, above = [published - 0.05, Vin, 10.0], [published + 0.05, Vin, 10.0]
            period(params) = detect_discrete_map_period(sys, params, start, 20_000, 4, 1e-6, Inf).period
            @test period(below) == 1
            @test period(above) != 1
            orbit = foldl((x, _) -> sys.f(x, below), 1:20_000; init=start)
            multipliers = eigvals(Matrix(ForwardDiff.jacobian(x -> sys.f(x, below), orbit)))
            @test minimum(real, multipliers) ≈ -1 atol=0.02
        end
    end

    @testset "switching_map forwards switching events" begin
        desc = buck_converter_description()
        sys  = switching_map(desc)
        evts = switching_events(sys)
        @test [e.name for e in evts] == ["switch-time-period-border", "switch-time-lower-border"]

        desc2 = boost_converter_description()
        sys2  = switching_map(desc2)
        evts2 = switching_events(sys2)
        @test length(evts2) == 2
        @test Set(e.name for e in evts2) ==
              Set(["on-time-lower-border", "on-time-upper-border"])

        # With V = Ein the current cannot rise. It never reaches the reference unless it starts there.
        period_border = evts[1].guard
        @test period_border(SVector(10.0, 0.7), [0.8, 10.0]) == Inf
        @test period_border(SVector(10.0, 0.8), [0.8, 10.0]) < 0

        boost_singular = [event.guard(SVector(15.0, 1.2), [1.2, 10.0, 20.0, -10_000.0])
                          for event in evts2]
        @test all(isinf, boost_singular)
        @test all(value -> !isnan(value), boost_singular)
    end

    @testset "Parameter-dependent period" begin
        # Period callable: T(p) = p[1] (first param is period).
        A = SMatrix{2,2}(-1.0, 0.0, 0.0, -1.0)
        b = SVector(0.0, 0.0)
        desc = SwitchingCircuitDescription(
            (AffineModeSpec(A, b),), p -> p[1];
            param_names=[:T_period], name="Test")
        sys = switching_map(desc)
        x0 = SVector(1.0, 0.0)
        # x(T) = [e^{-T}, 0]; check that different T values give different results.
        xT1 = sys.f(x0, [0.5])
        xT2 = sys.f(x0, [1.0])
        @test isapprox(xT1[1], exp(-0.5); atol=1e-12)
        @test isapprox(xT2[1], exp(-1.0); atol=1e-12)
        # Invalid T throws.
        @test_throws ArgumentError sys.f(x0, [0.0])
    end

end
