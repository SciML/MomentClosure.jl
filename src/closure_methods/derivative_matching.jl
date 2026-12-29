function multi_binomial(a, b)
    # take two vectors a and b as arguments and calculate
    # a product of binomials computed from the corresponding vector components
    # C^a_b = binomial(a₁,b₁) * binomial(a₂,b₂) * ... * binomial(a_n, β_n)
    if length(a) != length(b)
        throw(ErrorException("vector lengths are different for some reason"))
    else
        C = prod([binomial(a[i], b[i]) for i in eachindex(a)])
        return C
    end
end

# The exponents γ solving Aγ = b appear to always be integer-valued (as mentioned in the paper).
# While there is no proof that it holds generally, we assume integer powers for simpler symbolic
# manipulation.
function integer_exponents(γ)
    γ_int = round.(Int, γ)
    maximum(abs, γ .- γ_int; init = 0.0) < 1.0e-8 ||
        error("derivative matching gave non-integer exponents $γ")
    return γ_int
end

# Build ∏ᵢ vals[i]^exps[i] directly as num / den so we avoid invoking multivariate GCD
function _power_product(vals, exps)
    num = 1
    den = 1
    for (v, e) in zip(vals, exps)
        if e > 0
            num *= v^e
        elseif e < 0
            den *= v^(-e)
        end
    end
    return isone(den) ? num : num / den
end

function derivative_matching(sys::MomentEquations, binary_vars::Array{Int, 1} = Int[])

    closure_exp = OrderedDict()
    closure = OrderedDict() # additional dict to hold not expanded symbolic expressions

    N = sys.N
    iv = get_iv(sys)

    if isempty(binary_vars)
        isbernoulli = false
    else
        sys = bernoulli_moment_eqs(sys, binary_vars)
        isbernoulli = true
    end

    # construct the raw moments up to mth order from the solved-for central moments
    if sys isa CentralMomentEquations
        M = sys.M
        closed_μ = central_to_raw_moments(N, sys.m_order; iv)
        μ = central_to_raw_moments(N, sys.q_order; iv)
    else
        M = Dict()
        μ = sys.μ
        closed_μ = copy(μ)
    end
    μ_symbolic = define_μ(N, sys.q_order, iv)

    # note that derivative matching is originally constructed by truncating at order of m_order+1
    # so if q_order > m_order + 1, we have to consider m_order+1, m_order+2, and so on in sequence
    # to build up the truncated raw moment expressions

    # iterator through all moments of lower order
    iter_k = vcat(sys.iter_1, sys.iter_m)
    sub = Dict()

    for order in (sys.m_order + 1):sys.q_order

        length_k = length(iter_k)

        # iterator through all moments of the current truncation order
        iter_order = filter(x -> sum(x) == order, sys.iter_q)

        # initialise matrix needed for linear system defined below
        A = Matrix{Float64}(undef, length_k, length_k)

        for m in iters_to_close(iter_order, binary_vars)

            # each higher order moment μ_m is a product of lower order moments ∏ᵣ₌₁ᵏ(μ_mᵣ)^γᵣ
            # the coefficients γᵣ (contained in vector γ) are obtained by solving a system
            # of k equations (k - no. of all lower order moments):
            # C^(m)_(mᵤ) = ∑ᵣ₌₁ᵏ γᵣ * C^(mᵣ)_(mᵤ), s = 1, ..., k
            # where C^(a)_(b) is a product of binomials, so that
            # C^(a)_(b) = binomial(a₁, b₁)*binomial(a₂, b₂)*...*binomial(aₙ, bₙ)
            # hence for each higher order moment we set up a linear system A*γ=b and solve it

            b = [multi_binomial(m, iter_k[i]) for i in 1:length_k]
            for i in 1:length_k
                for j in 1:length_k
                    A[i, j] = multi_binomial(iter_k[j], iter_k[i])
                end
            end

            γ = integer_exponents(A \ b)

            closed_μ[m] = simplify(_power_product((closed_μ[iter_k[i]] for i in 1:length_k), γ); simplify_fractions = false)
            closure[μ_symbolic[m]] = simplify(_power_product((μ[iter_k[i]] for i in 1:length_k), γ); simplify_fractions = false)

            perms = closure_perms(m, binary_vars)

            for iter_perm in perms

                iter_perm_ind = sortperm(sortperm(iter_perm))
                for i in iter_k
                    sub[μ_symbolic[i]] = μ_symbolic[i[iter_perm_ind]]
                end

                if sys isa CentralMomentEquations
                    # include the closed moments
                    for i in iter_k
                        sum(i) > 1 && (sub[M[i]] = M[i[iter_perm_ind]])
                    end
                end

                iter_perm = Tuple(iter_perm)
                closed_μ[iter_perm] = substitute(closed_μ[m], sub)
                closure[μ_symbolic[iter_perm]] = substitute(closure[μ_symbolic[m]], sub)
            end

        end

        iter_k = vcat(iter_k, iter_order)

    end

    if typeof(sys) == CentralMomentEquations
        # construct the corresponding truncated expressions of higher order
        # central moments from the obtained raw moment expressions
        raw_to_central = raw_to_central_moments(N, sys.q_order, μ = closed_μ, bernoulli = isbernoulli, iv = iv)
        central_to_raw = central_to_raw_moments(N, sys.q_order; iv)
        closure_M = OrderedDict()
        for i in sys.iter_q
            closure_exp[sys.M[i]] = raw_to_central[i]
            expr = expand(central_to_raw[i] - sys.M[i])
            closure_M[sys.M[i]] = simplify(closure[μ_symbolic[i]] - expr; simplify_fractions = false)
        end
        closure = closure_M
    else
        for i in sys.iter_q
            closure_exp[sys.μ[i]] = closed_μ[i]
        end
    end

    return close_eqs(sys, closure_exp, closure, false)

end
