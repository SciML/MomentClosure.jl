# All index tuples of n species with total order d
gen_iter(n::Int, d::Int) = Tuple.(multiexponents(n, d))

function construct_iter_all(N::Int, order::Int)
    return mapreduce(vcat, 0:order) do d
        Base.sort(gen_iter(N, d), rev = true)
    end
end

# Symbolic rules to expand expressions avoiding binomial expansion and fraction simplification
const expansion_rule_mul = @acrule ~x * +(~~ys) => sum(map(y -> ~x * y, ~~ys))
const expansion_rule_div = @rule +(~~xs) / ~a => sum(map(x -> x / ~a, ~~xs))
const expand_mod = Fixpoint(Prewalk(Chain((expansion_rule_div, expansion_rule_mul))))

# Moment variables of a system (including numbers such as the zeroth-order moment)
function moment_vars(sys::MomentEquations)
    sys isa ClosedMomentEquations && return moment_vars(sys.open_eqs)
    ms = collect(values(sys.μ))
    sys isa CentralMomentEquations && append!(ms, values(sys.M))
    return ms
end

# Split a term in moment expression c * m / d into a product of moment-dependent factors m
# (e.g. μ₁₀^2 * μ₀₁ or exp(μ₁₀)), coefficient c, and denominator d (which can depend on moments).
function split_moment_term(term, moments)
    term = unwrap(term)
    if isdiv(term)
        num, den = arguments(term)
        m, c, d = split_moment_term(num, moments)
        return m, c, d * den
    elseif ismul(term)
        m, c, d = 1, 1, 1
        for arg in arguments(term)
            m_arg, c_arg, d_arg = split_moment_term(arg, moments)
            m *= m_arg
            c *= c_arg
            d *= d_arg
        end
        return m, c, d
    elseif query(x -> x in moments, term)  # term depends on the moments
        return term, 1, 1
    else
        return 1, term, 1
    end
end

# Split a denominator into its numeric factor and symbolics (-2Ω² → (-2, Ω²)).
# For a sum, take out the gcd of the numeric factors of its terms (2Ω + 2 → (2, Ω + 1))
function split_numeric_factor(d)
    d = value(d)
    d isa Number && return d, 1
    if isadd(d)
        cs = [first(split_numeric_factor(t)) for t in arguments(d)]
        all(c -> c isa Union{Integer, Rational}, cs) || return 1, d
        # ensure -Ω - 1 and Ω + 1 share a key
        c1 = first(split_numeric_factor(first(sorted_arguments(d))))
        g = c1 < 0 ? -reduce(gcd, cs) : reduce(gcd, cs)
        isone(g) && return 1, d
        return g, tidy_rationals(value(sum(exact_div(t, g) for t in arguments(d))))
    end
    ismul(d) || return 1, d
    c, rest = 1, 1
    for arg in arguments(d)
        v = value(arg)
        v isa Number ? (c *= v) : (rest *= v)
    end
    return c, rest
end

# Divide keeping integer and rational arithmetic exact (a / 2 → a * 1//2)
function exact_div(a, b)
    b = value(b)
    b isa Number && isone(b) && return a
    return b isa Union{Integer, Rational} ? a * (1 // b) : a / b
end

# Replace whole-number rationals by integers (2//1 → 2)
int_rational(x) = (v = value(x); v isa Rational && isone(denominator(v)) ? numerator(v) : nothing)
const tidy_rationals = Prewalk(PassThrough(int_rational))

"""
    collect_moments(expr, moments)

Expand `expr` and collect like terms with respect to `moments`: terms with the same
moment-dependent factor and the same denominator are combined and tidied up.
"""
function collect_moments(expr, moments)
    expr = value(expr)
    expr isa Number && return expr
    moments = Set(unwrap(m) for m in moments if !(value(m) isa Number))
    expr = expand_mod(expr)
    terms = isadd(expr) ? arguments(expr) : (expr,) # term of form c * m / d
    groups = Dict{Any, Any}()  # (m, d) => c
    for term in terms
        m, c, d = split_moment_term(term, moments)
        k, d_sym = split_numeric_factor(d)
        key = (m, d_sym)
        groups[key] = get(groups, key, 0) + exact_div(c, k)
    end
    out = 0
    for ((m, d), c) in groups
        _iszero(c) && continue
        c = c isa BasicSymbolic ? tidy_rationals(c) : c
        out += exact_div(c * m, d)
    end
    return value(out)
end

# Build a moment variable `name(iv)` equivalent to `@variables name(iv)`.
make_moment_var(name::Symbol, iv) = only(@variables $name(iv))

function derivative_variable(expr)
    expr = value(expr)
    while isterm(expr) && operation(expr) isa Differential
        expr = first(arguments(expr))
    end
    return expr
end


function define_moments(prefix::Char, iter::AbstractVector, iv::BasicSymbolic; central::Bool = false)
    ms = OrderedDict{eltype(iter), Any}()
    for idx in iter
        if sum(idx) == 0
            ms[idx] = 1 # zeroth-order raw moment is 1
        elseif central && sum(idx) == 1
            ms[idx] = 0 # first-order central moment is 0
        else
            name = Symbol(prefix, map_subscripts(join(idx)))
            ms[idx] = setmetadata(make_moment_var(name, iv), Symbolics.VariableSource, (:momentclosure, name))
        end
    end
    return ms
end

define_μ(iter::AbstractVector, iv::BasicSymbolic) = define_moments('μ', iter, iv)
define_μ(iter::AbstractVector, iv::Num = default_t()) = define_μ(iter, value(iv))
define_μ(N::Int, order::Int, iv = default_t()) = define_μ(construct_iter_all(N, order), iv)

define_M(iter::AbstractVector, iv::BasicSymbolic) = define_moments('M', iter, iv; central = true)
define_M(iter::AbstractVector, iv::Num = default_t()) = define_M(iter, value(iv))
define_M(N::Int, order::Int, iv = default_t()) = define_M(construct_iter_all(N, order), iv)

function extract_variables(eqs::Array{Equation, 1}, μ, M = [])

    vars = vcat(values(μ)..., values(M)...)
    # extract variables from rhs of each equation
    eq_vars = unique(vcat(get_variables.(eqs)...))
    # get_variables changes the metadata so have to be careful here...
    intersect!(vars, eq_vars)
    # need this as get_variables does not extract var from `Differential(t)(var(t))`
    diff_vars = derivative_variable.(getproperty.(eqs, :lhs))
    # filter out the unique ones
    return unique(vcat(diff_vars, vars))
    # the correct ordering *should* be preserved

end


## Set of functions to deconstruct polynomial propensities ##

#=
    Consider a polynomial propensity function: a₁ = x^2 + c₁*y²*x,
    where x(t) and y(t) are the molecule numbers variables and c₁ is reaction parameter
    First we need to split a₁ into separate terms, i.e. x^2 and c₁*y²*x. Then we
    determine the independent multiplication factor in each term (1 and c₁). Finally,
    we obtain the power each variable is raised to in each term (x to power 2 in term 1;
    x to power 1 and y to power 2 in term 2). Having this information we can proceed
    in constructing raw moment equations. IF any propensity function is non-polynomial
    then the function `polynomial_propensities` will throw an error.
=#

isvar(x, vars) = any(isequal(x), vars)

# Check that the given expression does NOT depend on the given variables `vars` (expr is constant wrt. vars)
isconstant(expr, vars, iv) = !iscall(expr) || (!isvar(expr, vars) && all(arg -> isconstant(arg, vars, iv), arguments(expr)))

function split_factor_pow(expr, iv, vars)
    base, exp = arguments(expr)
    # SymbolicUtils wraps integer exponents as symbolic constants, so unwrap before checking.
    exp = value(exp)
    exp isa Integer || error("Unexpected exponent: $expr")

    factor, powers = split_factor(base, iv, vars)
    return factor^exp, powers .* exp
end

function split_factor_mul(expr, iv, vars)
    powers = zeros(Int, length(vars))
    factor = 1

    for arg in arguments(expr)
        factor_arg, power_arg = split_factor(arg, iv, vars)
        factor *= factor_arg
        powers .+= power_arg
    end

    return factor, powers
end

function split_factor_div(expr, iv, vars)
    num, denom = arguments(expr)
    isconstant(denom, vars, iv) || error("The denominator $denom in propensity $expr is not constant.")

    factor, powers = split_factor(num, iv, vars)

    return factor / denom, powers
end

function split_factor(expr, iv, vars)

    return if ispow(expr)
        split_factor_pow(expr, iv, vars)
    elseif ismul(expr)
        split_factor_mul(expr, iv, vars)
    elseif isdiv(expr)
        split_factor_div(expr, iv, vars)
    elseif isconstant(expr, vars, iv)
        expr, zeros(Int, length(vars))
    elseif isvar(expr, vars)
        1, Int.(map(isequal(expr), vars))
    else
        error("Expression $expr could not be parsed correctly!")
    end
end


function polynomial_propensity_div(expr, iv, vars)
    num, denom = arguments(expr)
    isconstant(denom, vars, iv) || error("The denominator $denom in propensity $expr is not constant.")
    factors, powers = polynomial_propensity(num, iv, vars)
    return factors ./ denom, powers
end

function polynomial_propensity_add(expr, iv, vars)
    factors = []
    powers = Vector{Int}[]

    for term in arguments(expr)
        factor_term, power_term = try
            split_factor(term, iv, vars)
        catch e
            error("Propensity function $term is non-polynomial? \n" * string(e))
        end
        push!(factors, factor_term)
        push!(powers, power_term)
    end

    return factors, powers
end

function polynomial_propensity(expr, iv, vars)
    return if isdiv(expr)
        polynomial_propensity_div(expr, iv, vars)
    elseif isadd(expr)
        polynomial_propensity_add(expr, iv, vars)
    else
        factor, powers = split_factor(expr, iv, vars)
        [factor], [powers]
    end
end

function polynomial_propensities(arr::AbstractArray, iv::BasicSymbolic, smap::AbstractDict)
    vars = [ x for (x, _) in Base.sort(collect(smap), by = x -> x[2]) ]

    all_factors = Array{Vector}(undef, size(arr))
    all_powers = Array{Vector{Vector{Int}}}(undef, size(arr))

    for (rind, expr) in enumerate(arr)
        expr = expand(expr)
        all_factors[rind], all_powers[rind] = polynomial_propensity(expr, iv, vars)
    end

    max_power = maximum(sum.(vcat(all_powers...)))
    return all_factors, all_powers, max_power
end
