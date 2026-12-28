# Equilibria, invariant subspaces and eigenvalue test functions for connecting orbits.

# The field is evaluated at t = 0, so only autonomous systems are supported.
function _ode_field(sys::ContinuousODE)
    f! = sys.f
    return function (u::AbstractVector, p::AbstractVector)
        T = promote_type(eltype(u), eltype(p))
        du = Vector{T}(undef, length(u))
        f!(du, u, p, zero(T))
        return du
    end
end

_field_jacobian(field, x::AbstractVector, p::AbstractVector) =
    ForwardDiff.jacobian(u -> field(u, p), x)

function _solve_saddle(field, x0::AbstractVector, p::AbstractVector;
                       tol::Float64=1e-11, maxiter::Int=100)
    x = collect(float.(x0))
    r = field(x, p)
    rnorm = norm(r)
    converged = rnorm <= tol
    iter = 0
    while !converged && iter < maxiter
        J = _field_jacobian(field, x, p)
        local δ
        try
            δ = J \ (-r)
        catch
            δ = pinv(J) * (-r)
        end
        step = 1.0
        newx = x .+ step .* δ
        newr = field(newx, p)
        # Backtracking keeps the Newton step from overshooting shallow saddles.
        while norm(newr) > rnorm && step > 1e-6
            step /= 2
            newx = x .+ step .* δ
            newr = field(newx, p)
        end
        x, r = newx, newr
        rnorm = norm(r)
        converged = rnorm <= tol
        iter += 1
    end
    return x, converged, rnorm
end

function _hyperbolic_split(A::AbstractMatrix; tol::Float64=1e-8)
    vals = eigvals(Matrix{Float64}(A))
    reparts = real.(vals)
    gap = minimum(abs.(reparts))
    if gap <= tol
        throw(ArgumentError(
            "Saddle is non-hyperbolic (an eigenvalue lies on the imaginary axis, " *
            "min|Re λ| = $(gap)); a connecting-orbit projection is not defined here."))
    end
    ns = count(<(0), reparts)
    nu = count(>(0), reparts)
    return ns, nu, gap
end

# Orthonormal bases of the stable (Ws) and unstable (Wu) invariant subspaces of Aᵀ. Wsᵀ(u - x) = 0 puts u - x into
# the unstable subspace of A, Wuᵀ(u - x) = 0 into the stable one. The ordered real Schur form keeps the bases real
# for complex eigenvalues.
function _left_invariant_bases(A::AbstractMatrix; tol::Float64=1e-8)
    Af = Matrix{Float64}(A)
    ns, nu, _ = _hyperbolic_split(Af; tol=tol)
    F = schur(collect(Af'))
    stable_sel = real.(F.values) .< 0
    Fs = ordschur(F, stable_sel)
    Ws = Fs.Z[:, 1:ns]
    unstable_sel = real.(F.values) .> 0
    Fu = ordschur(F, unstable_sel)
    Wu = Fu.Z[:, 1:nu]
    return Ws, Wu, ns, nu
end

function _leading_eigen(A::AbstractMatrix)
    E = eigen(Matrix{Float64}(A))
    vals = E.values
    vecs = E.vectors
    stable_idx = findall(<(0), real.(vals))
    unstable_idx = findall(>(0), real.(vals))
    # Nearest to the imaginary axis first.
    sort!(stable_idx; by=i -> real(vals[i]), rev=true)
    sort!(unstable_idx; by=i -> real(vals[i]))
    leading_stable = isempty(stable_idx) ? nothing : vals[stable_idx[1]]
    leading_unstable = isempty(unstable_idx) ? nothing : vals[unstable_idx[1]]
    return (
        values=vals,
        vectors=vecs,
        stable_idx=stable_idx,
        unstable_idx=unstable_idx,
        leading_stable=leading_stable,
        leading_unstable=leading_unstable,
    )
end

_re(x) = real(x)

# Returns code => (value, status); the functions are listed at `homoclinic_special_point_label`. The status is
# `:available`, or `:unavailable` with NaN if a double-eigenvalue test finds fewer than two real eigenvalues.
function _eigen_test_functions(A::AbstractMatrix)
    info = _leading_eigen(A)
    tests = Dict{Symbol, Tuple{Float64, Symbol}}()
    μ1 = info.leading_stable
    λ1 = info.leading_unstable
    (μ1 === nothing || λ1 === nothing) && return tests

    reμ1 = _re(μ1)
    reλ1 = _re(λ1)
    μ1_focus = abs(imag(μ1)) > 1e-9
    λ1_focus = abs(imag(λ1)) > 1e-9
    if μ1_focus || λ1_focus
        tests[(μ1_focus && λ1_focus) ? :nff : :nsf] = (reμ1 + reλ1, :available)
    else
        tests[:nns] = (reμ1 + reλ1, :available)
    end
    μ1_focus && (tests[:sh] = (reμ1 + reλ1, :available))
    tests[:bt] = (reμ1 * reλ1, :available)
    tests[:nch] = (reμ1, :available)

    # The real parts of a complex pair are equal, so their difference of 0 would give a false event.
    _is_real_eig(v) = abs(imag(v)) <= 1e-9
    stable_vals = info.values[info.stable_idx]
    unstable_vals = info.values[info.unstable_idx]
    stable_real_only = sort(real.(filter(_is_real_eig, stable_vals)); rev=true)
    unstable_real_only = sort(real.(filter(_is_real_eig, unstable_vals)))

    if length(stable_vals) >= 2
        if length(stable_real_only) >= 2
            tests[:drs] = (stable_real_only[1] - stable_real_only[2], :available)
        else
            tests[:drs] = (NaN, :unavailable)
        end
    end
    if length(unstable_vals) >= 2
        if length(unstable_real_only) >= 2
            tests[:dru] = (unstable_real_only[1] - unstable_real_only[2], :available)
        else
            tests[:dru] = (NaN, :unavailable)
        end
    end
    if length(stable_real_only) >= 3
        tests[:tls] = (stable_real_only[2] - stable_real_only[3], :available)
    end
    if length(unstable_real_only) >= 3
        tests[:tlu] = (unstable_real_only[2] - unstable_real_only[3], :available)
    end
    return tests
end
