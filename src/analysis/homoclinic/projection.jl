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

# Orthonormal basis of the invariant subspace of the matrix with the Schur form `F` for the eigenvalues whose real
# part satisfies `selected`. The ordered real Schur form keeps it real for complex eigenvalues.
function _invariant_basis(F::Schur, selected)
    chosen = selected.(real.(F.values))
    return ordschur(F, chosen).Z[:, 1:count(chosen)]
end

# Bases of the stable (Ws) and unstable (Wu) invariant subspaces of Aᵀ. Wsᵀ(u - x) = 0 puts u - x into the unstable
# subspace of A, Wuᵀ(u - x) = 0 into the stable one.
function _left_invariant_bases(A::AbstractMatrix; tol::Float64=1e-8)
    ns, nu, _ = _hyperbolic_split(A; tol=tol)
    F = schur(Matrix{Float64}(A'))
    return _invariant_basis(F, <(0)), _invariant_basis(F, >(0)), ns, nu
end

_is_real_eigenvalue(v) = abs(imag(v)) <= 1e-9

function _leading_eigen(A::AbstractMatrix)
    E = eigen(Matrix{Float64}(A))
    vals = E.values
    vecs = E.vectors
    stable_idx = findall(<(0), real.(vals))
    unstable_idx = findall(>(0), real.(vals))
    # Nearest to the imaginary axis first.
    sort!(stable_idx; by=i -> real(vals[i]), rev=true)
    sort!(unstable_idx; by=i -> real(vals[i]))
    return (
        values=vals,
        vectors=vecs,
        stable_idx=stable_idx,
        unstable_idx=unstable_idx,
    )
end

# Real part of a complex pair minus the real eigenvalue, for a leading triple that consists of these two.
function _pair_minus_real(triple::AbstractVector{<:Number})
    count(_is_real_eigenvalue, triple) == 1 || return nothing
    single = findfirst(_is_real_eigenvalue, triple)
    pair = triple[setdiff(1:3, single)]
    isapprox(pair[1], conj(pair[2]); rtol=1e-8) || return nothing
    return real(pair[1]) - real(triple[single])
end

# Returns code => (value, status); the functions are listed at `homoclinic_special_point_label`. The status is
# `:available`, or `:unavailable` with NaN if the leading eigenvalues are not of the type that the test compares.
function _eigen_test_functions(A::AbstractMatrix)
    info = _leading_eigen(A)
    tests = Dict{Symbol, Tuple{Float64, Symbol}}()
    stable = info.values[info.stable_idx]
    unstable = info.values[info.unstable_idx]
    (isempty(stable) || isempty(unstable)) && return tests

    is_real = _is_real_eigenvalue
    ρ = maximum(abs, info.values)
    # Rounding errors of a value that is zero for the whole curve must not change its sign.
    function record!(code, value, scale=ρ)
        value === nothing && return tests[code] = (NaN, :unavailable)
        return tests[code] = (abs(value) <= 1e-12 * scale ? 0.0 : Float64(value), :available)
    end
    reμ1 = real(stable[1])
    reλ1 = real(unstable[1])
    neutral = is_real(stable[1]) && is_real(unstable[1]) ? :nns :
              is_real(stable[1]) || is_real(unstable[1]) ? :nsf : :nff
    record!(neutral, reμ1 + reλ1)
    is_real(stable[1]) || record!(:sh, reμ1 + reλ1)
    record!(:bt, reμ1 * reλ1, ρ^2)
    record!(:nch, reμ1)

    for (own, other, double, divergent, triple) in
            ((stable, unstable, :drs, :nds, :tls), (unstable, stable, :dru, :ndu, :tlu))
        length(own) >= 2 || continue
        discriminant = (own[1] - own[2])^2
        # Real for two real eigenvalues and for a complex pair, with opposite signs.
        same_type = is_real(own[1]) == is_real(own[2]) && is_real(discriminant)
        record!(double, same_type ? real(discriminant) : nothing, ρ^2)
        !is_real(own[1]) && same_type && record!(divergent, real(own[1]) + real(own[2]) + real(other[1]))
        length(own) >= 3 && record!(triple, _pair_minus_real(own[1:3]))
    end
    return tests
end

# --- eigenvectors with a consistent orientation ---

# Leading eigenvector `right` and the left one `left` with leftᵀ right > 0. The status is `:degenerate` if the
# eigenvalue is complex or if the leading eigenvector is not the continuation of the previous one.
struct _LeadingDirection
    right::Vector{Float64}
    left::Vector{Float64}
    status::Symbol
end

struct _SaddleSide
    basis::Matrix{Float64}
    leading::_LeadingDirection
end

struct _SaddleFrame
    stable::_SaddleSide
    unstable::_SaddleSide
end

function _align_basis!(basis::AbstractMatrix, previous::AbstractMatrix)
    if size(basis) == size(previous) && det(previous' * basis) < 0
        basis[:, 1] .*= -1
    end
    return basis
end

function _leading_direction(info, dual, idx::Vector{Int}, previous)
    vectors = info.vectors
    n = size(vectors, 1)
    leading = info.values[idx[1]]
    _is_real_eigenvalue(leading) || return _LeadingDirection(zeros(n), zeros(n), :degenerate)
    right = normalize(real.(vectors[:, idx[1]]))
    left = normalize(real.(dual.vectors[:, argmin(abs.(dual.values .- leading))]))
    status = :available
    if previous !== nothing
        dot(right, previous.right) < 0 && (right .*= -1)
        # Two real eigenvalues can change places, which makes another eigenvector the leading one.
        overlaps = [abs(dot(vectors[:, i], previous.right)) for i in idx]
        overlaps[1] < maximum(overlaps) && (status = :degenerate)
    end
    dot(left, right) < 0 && (left .*= -1)
    return _LeadingDirection(right, left, status)
end

# Eigenvectors have an arbitrary sign. It is taken over from the previous point of the curve, because a jump would
# look like a zero of a flip test.
function _saddle_frame(A::AbstractMatrix, previous::Union{Nothing, _SaddleFrame}=nothing)
    info = _leading_eigen(A)
    dual = eigen(Matrix{Float64}(A'))
    F = schur(Matrix{Float64}(A))
    function side(selected, idx, name)
        basis = _invariant_basis(F, selected)
        previous === nothing && return _SaddleSide(basis, _leading_direction(info, dual, idx, nothing))
        prior = getfield(previous, name)
        return _SaddleSide(_align_basis!(basis, prior.basis), _leading_direction(info, dual, idx, prior.leading))
    end
    return _SaddleFrame(side(<(0), info.stable_idx, :stable), side(>(0), info.unstable_idx, :unstable))
end
