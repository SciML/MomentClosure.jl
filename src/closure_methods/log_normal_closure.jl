function log_normal_closure(sys::MomentEquations, binary_vars::Array{Int, 1} = Int[])

    closure = OrderedDict()
    closure_exp = OrderedDict()
    N = sys.N
    iv = get_iv(sys)

    if isempty(binary_vars)
        isbernoulli = false
    else
        sys = bernoulli_moment_eqs(sys, binary_vars)
        isbernoulli = true
    end

    # closure needs second-order moments
    isempty(sys.iter_q) && return close_eqs(sys, closure_exp, closure, false)
    sys.m_order >= 2 || throw(ArgumentError("log-normal closure requires m_order ≥ 2"))

    if sys isa CentralMomentEquations
        M = sys.M
        μ = central_to_raw_moments(N, sys.m_order; iv)
        μ_symbolic = define_μ(N, sys.q_order, iv)
    else
        M = Dict()
        μ = copy(sys.μ)
        μ_symbolic = copy(μ)
    end

    Σ = Dict()
    for j in 1:N
        for k in j:N
            eⱼ = sys.iter_1[j]
            eₖ = sys.iter_1[k]
            if sys isa CentralMomentEquations
                Σ[(j, k)] = 1 + M[eⱼ .+ eₖ] / (μ[eⱼ] * μ[eₖ])
            else
                Σ[(j, k)] = μ[eⱼ .+ eₖ] / (μ[eⱼ] * μ[eₖ])
            end
        end
    end

    iter_k = vcat(sys.iter_1, sys.iter_m) # iterator through all moments of lower order
    sub = Dict()
    unique_iter_q = iters_to_close(sys.iter_q, binary_vars)

    for i in unique_iter_q
        term = prod([μ[sys.iter_1[j]]^i[j] for j in 1:N])
        for j in 1:N
            for k in (j + 1):N
                term *= Σ[j, k]^(i[j] * i[k])
            end
            term *= Σ[j, j]^(i[j] * (i[j] - 1) ÷ 2) # ÷ - Integer divide
        end
        μ[i] = simplify(term; simplify_fractions = false)
        closure[μ_symbolic[i]] = μ[i]

        perms = closure_perms(i, binary_vars)

        for iter_perm in perms

            iter_perm_ind = sortperm(sortperm(iter_perm))
            for r in iter_k
                sub[μ_symbolic[r]] = μ_symbolic[r[iter_perm_ind]]
            end

            if sys isa CentralMomentEquations
                for r in sys.iter_m
                    sub[M[r]] = M[r[iter_perm_ind]]
                end
            end

            iter_perm = Tuple(iter_perm)
            μ[iter_perm] = substitute(μ[i], sub)
            closure[μ_symbolic[iter_perm]] = μ[iter_perm]
        end
    end

    if sys isa CentralMomentEquations
        # construct the corresponding truncated expressions of higher order
        # central moments from the obtained log-normal raw moment expressions
        raw_to_central = raw_to_central_moments(N, sys.q_order, μ = μ, bernoulli = isbernoulli, iv = iv)
        central_to_raw = central_to_raw_moments(N, sys.q_order; iv)
        closure_M = OrderedDict()
        for i in sys.iter_q
            closure_exp[M[i]] = expand_mod(raw_to_central[i])
            closure_M[M[i]] = closure[μ_symbolic[i]] - (central_to_raw[i] - M[i])
            closure_M[M[i]] = expand_mod(closure_M[M[i]])
        end
        closure = closure_M
    else
        closure_exp = closure
    end

    return close_eqs(sys, closure_exp, closure, false)
end
