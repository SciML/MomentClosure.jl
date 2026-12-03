function zero_closure(sys::MomentEquations, binary_vars::Array{Int, 1} = Int[])

    closure = OrderedDict()
    closure_exp = OrderedDict()

    if !isempty(binary_vars)
        sys = bernoulli_moment_eqs(sys, binary_vars)
    end

    if sys isa CentralMomentEquations
        for i in sys.iter_q
            closure[sys.M[i]] = 0
            closure_exp[sys.M[i]] = 0
        end
    else
        μ = copy(sys.μ)
        #μ_symbolic = copy(get_μ(sys))
        raw_to_central = raw_to_central_moments(sys.N, sys.q_order; iv = get_iv(sys))

        unique_iter_q = iters_to_close(sys.iter_q, binary_vars)
        sub = Dict()

        for i in unique_iter_q
            μ[i] = -(raw_to_central[i] - μ[i])
            closure[sys.μ[i]] = simplify(μ[i], expand = true)
            μ[i] = simplify(substitute(μ[i], closure_exp), expand = true)
            closure_exp[sys.μ[i]] = μ[i]

            perms = closure_perms(i, binary_vars)

            for iter_perm in perms

                iter_perm_ind = sortperm(sortperm(iter_perm))
                for r in sys.iter_all
                    sub[sys.μ[r]] = sys.μ[r[iter_perm_ind]]
                end

                iter_perm = Tuple(iter_perm)
                closure[sys.μ[iter_perm]] = substitute(closure[sys.μ[i]], sub)
                closure_exp[sys.μ[iter_perm]] = substitute(closure_exp[sys.μ[i]], sub)
            end

        end
    end
    return close_eqs(sys, closure_exp, closure, true)

end
