# All index tuples of n species with total order d
gen_iter(n::Int, d::Int) = Tuple.(multiexponents(n, d))

function construct_iter_all(N::Int, order::Int)
    return mapreduce(vcat, 0:order) do d
        Base.sort(gen_iter(N, d), rev = true)
    end
end

# Expand expressions avoiding binomial expansion and fraction simplification
function expand_mod(expr)
    ex = value(expr)
    if isadd(ex)
        args = arguments(ex)
        new_args = map(expand_mod, args)
        return all(splat(===), zip(args, new_args)) ? ex : sum(new_args)
    elseif isdiv(ex)
        num, den = arguments(ex)
        new_num = expand_mod(num)
        new_den = expand_mod(den)
        if isadd(new_num)
            return sum(t -> t / new_den, arguments(new_num))
        end
        return (new_num === num && new_den === den) ? ex : new_num / new_den
    elseif ismul(ex)
        args = arguments(ex)
        new_args = map(expand_mod, args)
        if !any(isadd, new_args)
            return all(splat(===), zip(args, new_args)) ? ex : prod(new_args)
        end
        acc = Any[1]
        for arg in new_args
            if isadd(arg)
                terms = arguments(arg)
                next = Vector{Any}(undef, length(acc) * length(terms))
                idx = 1
                for p in acc, t in terms
                    next[idx] = p * t
                    idx += 1
                end
                acc = next
            else
                for i in eachindex(acc)
                    acc[i] = acc[i] * arg
                end
            end
        end
        return length(acc) == 1 ? acc[1] : sum(acc)
    elseif iscall(ex)
        args = arguments(ex)
        new_args = map(expand_mod, args)
        return all(splat(===), zip(args, new_args)) ? ex :
            maketerm(typeof(ex), operation(ex), new_args, metadata(ex))
    else
        return ex
    end
end

# Parse moment variables in the equations as (variable, index, moment_type)
function moment_entries(eqs::MomentEquations)
    sys = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    entries = [(value(v), i, :raw) for (i, v) in sys.μ if !(value(v) isa Number)]
    if sys isa CentralMomentEquations
        append!(entries, (value(v), i, :central) for (i, v) in sys.M if !(value(v) isa Number))
    end
    return entries
end

# Moment variables of a system
moment_vars(sys::MomentEquations) = first.(moment_entries(sys))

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

# Split an expression into its numeric factor and symbolics (-2Ω² → (-2, Ω²)).
# For a sum, take out the gcd of the numeric factors of its terms (2Ω + 2 → (2, Ω + 1))
function split_numeric_factor(d)
    d = value(d)
    d isa Number && return d, 1
    if isadd(d)
        cs = [first(split_numeric_factor(t)) for t in arguments(d)]
        cs = [c isa AbstractFloat && isinteger(c) ? Int(c) : c for c in cs] # integer-valued float case
        all(c -> c isa Union{Integer, Rational}, cs) || return 1, d
        # ensure -Ω - 1 and Ω + 1 share a key
        c1 = first(split_numeric_factor(first(sorted_arguments(d))))
        g = c1 < 0 ? -reduce(gcd, cs) : reduce(gcd, cs)
        isone(g) && return 1, d
        return g, tidy_numbers(value(sum(exact_div(t, g) for t in arguments(d))))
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

# Replace whole-number rationals and floats by integers (2//1 → 2, 2.0 → 2)
function int_number(x)
    v = value(x)
    v isa Rational && isone(denominator(v)) && return numerator(v)
    v isa AbstractFloat && isinteger(v) && abs(v) <= maxintfloat(Float64) && return Int(v)
    return nothing
end
function tidy_numbers(expr)
    r = int_number(expr)
    r !== nothing && return r
    ex = value(expr)
    iscall(ex) || return ex
    args = arguments(ex)
    new_args = map(tidy_numbers, args)
    return all(splat(===), zip(args, new_args)) ? ex :
        maketerm(typeof(ex), operation(ex), new_args, metadata(ex))
end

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
        c = c isa BasicSymbolic ? tidy_numbers(c) : something(int_number(c), c)
        # take a numeric factor k out of the coefficient, c = k * c_sym, and move its denominator
        # under d: (2a + 2b) → 2(a + b), ((-1//2)*a*m) / Ω² → (-a*m) / (2Ω²)
        k, c_sym = split_numeric_factor(c)
        k isa Union{Integer, Rational} || ((k, c_sym) = (1, c))
        out += exact_div(numerator(k) * c_sym * m, denominator(k) * d)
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
            # separate the indices if one has several digits
            sep = any(>(9), idx) ? "_" : ""
            name = Symbol(prefix, join((map_subscripts(string(i)) for i in idx), sep))
            ms[idx] = make_moment_var(name, iv)
        end
    end
    return ms
end

define_μ(iter::AbstractVector, iv::BasicSymbolic) = define_moments('μ', iter, iv)
define_μ(iter::AbstractVector, iv::Num) = define_μ(iter, value(iv))
define_μ(N::Int, order::Int, iv) = define_μ(construct_iter_all(N, order), iv)

define_M(iter::AbstractVector, iv::BasicSymbolic) = define_moments('M', iter, iv; central = true)
define_M(iter::AbstractVector, iv::Num) = define_M(iter, value(iv))
define_M(N::Int, order::Int, iv) = define_M(construct_iter_all(N, order), iv)

# The unknowns in the system of moment equations (open higher-order moments are not unknowns).
lhs_variables(eqs::AbstractVector{Equation}) = [derivative_variable(eq.lhs) for eq in eqs]


## Decomposition of polynomial propensities ##

#=
    A polynomial propensity such as a = x^2 + c₁*y^2*x, where x(t) and y(t) are molecule
    numbers and c₁ is a parameter, is split into separate terms (x^2 and c₁*y^2*x), with the
    factor of each term (1 and c₁) and the power of each species in it ([2, 0] and [1, 2]).
    These are used to construct the moment equations. A propensity that is not polynomial
    in the species raises an error.
=#

# Factors of a monomial (x^2*y → [(x, 2), (y, 1)], 1 → [])
function monomial_factors(mono)
    mono = value(mono)
    mono isa Number && return isone(mono) ? Tuple{Any, Int}[] : nothing
    factors = Tuple{Any, Int}[]
    for f in (ismul(mono) ? arguments(mono) : (mono,))
        value(f) isa Number && return nothing # coefficient
        base, e = ispow(f) ? (first(arguments(f)), value(last(arguments(f)))) : (f, 1)
        (e isa Integer && e >= 0) || return nothing # not a product of non-negative integer powers
        push!(factors, (base, e))
    end
    return factors
end

# Powers of the species vars in a monomial (x^2*y → [2, 1], 1 → [0, 0])
function monomial_powers(mono, vars)
    powers = zeros(Int, length(vars))
    factors = monomial_factors(mono)
    invalid() = ArgumentError(
        "expected a monomial in the species ($(join(vars, ", "))), got $(value(mono))"
    )
    isnothing(factors) && throw(invalid())
    for (base, e) in factors
        i = findfirst(isequal(base), vars)
        isnothing(i) && throw(invalid())
        powers[i] += e
    end
    return powers
end

function polynomial_propensities(arr::AbstractArray, smap::AbstractDict)
    vars = [unwrap(x) for (x, _) in Base.sort(collect(smap), by = x -> x[2])]
    var_set = Set(vars)

    all_factors = Array{Vector}(undef, size(arr))
    all_powers = Array{Vector{Vector{Int}}}(undef, size(arr))

    for (rind, orig_expr) in enumerate(arr)
        ex = unwrap(orig_expr)
        if _iszero(ex)
            all_factors[rind], all_powers[rind] = [0], [zeros(Int, length(vars))]
            continue
        end
        expanded = expand_mod(expand(ex))
        terms = isadd(expanded) ? arguments(expanded) : (expanded,)
        coeffs = Dict{Vector{Int}, Any}()
        for term in terms
            m, c, d = split_moment_term(term, var_set)
            query(x -> x in var_set, d) && error("Propensity function $orig_expr is non-polynomial")
            powers = try
                monomial_powers(m, vars)
            catch e
                e isa ArgumentError || rethrow()
                error("Propensity function $orig_expr is non-polynomial")
            end
            coeff = exact_div(c, d)
            coeffs[powers] = get(coeffs, powers, 0) + coeff
        end
        factors_r = Any[]
        powers_r = Vector{Int}[]
        for (p, c) in coeffs
            _iszero(c) && continue
            push!(factors_r, value(c))
            push!(powers_r, p)
        end
        if isempty(factors_r)
            all_factors[rind], all_powers[rind] = [0], [zeros(Int, length(vars))]
        else
            all_factors[rind] = factors_r
            all_powers[rind] = powers_r
        end
    end

    max_power = maximum(sum.(vcat(all_powers...)))
    return all_factors, all_powers, max_power
end
