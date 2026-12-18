# determine ⟨xⁿ⟩, the n-th moment of the stoichiometric matrix coefficient x
# which is allowed to be a random variable
# NOTE: only independent geometrically distributed variables can be resolved
# TODO: follow changes in Catalyst and extend the compatibility accordingly
# TODO: extend for other univariate discrete distributions

expected_coeff_mul(x) = prod(expected_coeff(a) for a in arguments(x))
function expected_coeff_pow(x)
    base, exp = arguments(x)
    # SymbolicUtils wraps integer exponents as symbolic constants, so unwrap to an Int.
    return expected_coeff(base, value(exp))
end
expected_coeff_term(x) = expected_coeff(x, 1)

function expected_coeff(x)
    return if ismul(x)
        expected_coeff_mul(x)
    elseif ispow(x)
        expected_coeff_pow(x)
    elseif isterm(x)
        expected_coeff_term(x)
    else
        x
    end
end

expected_coeff_add(x, n::Int) = sum(expected_coeff(a) for a in arguments(expand(x^n)))
expected_coeff_mul(x, n::Int) = prod(expected_coeff(a, n) for a in arguments(x))

function expected_coeff_div(x, n::Int)
    num, denom = arguments(x)
    return (expected_coeff(num, n) / expected_coeff(denom, n))
end

function expected_coeff_term(x, n::Int)
    return if isequal(operation(x), rand)
        args = arguments(x)
        isone(length(args)) || error("Unexpected arguments in $x")
        resolve_moment(operation(args[1]), arguments(args[1]), n)
    else
        x^n
    end
end

function expected_coeff(x, n::Int)
    iszero(n) && return 1 # ⟨x⁰⟩ = 1
    return if ismul(x)
        expected_coeff_mul(x, n)
    elseif isdiv(x)
        expected_coeff_div(x, n)
    elseif isadd(x)
        expected_coeff_add(x, n)
    elseif isterm(x)
        expected_coeff_term(x, n)
    else
        x^n
    end
end


function resolve_moment(d, args, n)
    isequal(d, Geometric) || throw(ArgumentError("Can only compute moments for the geometric distribution."))
    return geometric_raw_moment(args[1], n)
end

# Eulerian number A(n, k)
eulerian_number(n::Int, k::Int) = sum((-1)^j * binomial(big(n) + 1, j) * big(k - j + 1)^n for j in 0:(k + 1))

# convert to Int where possible
narrow_int(c::BigInt) = typemin(Int) <= c <= typemax(Int) ? Int(c) : c

# symbolic ⟨Xⁿ⟩ where X follows a geometric distribution with P(x) = (1 - p)ˣ p:
# ⟨Xⁿ⟩ = p Li₋ₙ(1 - p) = p⁻ⁿ Σᵢ A(n, i) (1 - p)ⁿ⁻ⁱ
function geometric_raw_moment(p, n::Int)
    iszero(n) && return 1
    # binomially expanding (1 - p)ⁿ⁻ⁱ gives Σᵢ A(n, i) (1 - p)ⁿ⁻ⁱ = Σₖ cₖ pᵏ, where
    # cₖ = (-1)ᵏ Σᵢ A(n, i) C(n - i, k) over i ≤ n - k, where C is the binomial coefficient
    coeffs = [(-1)^k * sum(eulerian_number(n, i) * binomial(big(n - i), k) for i in 0:(n - k)) for k in 0:n]
    suma = sum(narrow_int(coeffs[k + 1]) * p^k for k in 0:n)
    return simplify(expand(p^(-n) * suma))
end
