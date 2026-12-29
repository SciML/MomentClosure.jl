"""
    get_raw_moments(sol::EnsembleSolution, order::Int; naive::Bool=true, b::Int=2)

Given an `EnsembleSolution` of
[DifferentialEquations ensemble simulation](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Performing-an-Ensemble-Simulation),
return a Dictionary of raw moments computed up to the specified `order` at each time step.

# Notes
- For example, the dictionary key `(2,0,1)` maps to an array containing the values of
  the raw moment ``μ_{201}`` at each time step.
- It is assumed that the time steps are all at the same time point for all trajectories
  (i.e., fixed `dt` used by the integrator or values were saved using `saveat`, as discussed
  [here](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Time-steps-vs-time-points)).
- Moments are computed using [Cumulants.jl](https://github.com/iitis/Cumulants.jl) internally.
  The naive algorithm of moment tensor calculations (`naive=true`) is usually faster for small
  systems but the [proposed novel algorithm](https://arxiv.org/pdf/1701.05420.pdf) (`naive=false`)
  *should* be more efficient in case of many marginal variables. The
  [block size](https://github.com/iitis/Cumulants.jl#block-size) `b` can also be specified for the
  novel algorithm and may have a significant effect on its performance.
- Only useful if higher order moments are needed: DifferentialEquations
  has a number of far more efficient and flexible ensemble statistics functions for
  means, variances and correlations, see
  [this tutorial](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Analyzing-an-Ensemble-Experiment)
  for more details.
"""
function get_raw_moments(sol::EnsembleSolution, order::Int; naive::Bool = true, b::Int = 2)

    # TODO: improve performance (it's rather poor now)
    # TODO: consider dropping the Dict and using DiffEqArrays

    if naive
        f_alg = naivemoment
        b = ()
    else
        f_alg = moment
    end

    no_t_pts = length(sol.u[1].u)
    N = length(sol.u[1].u[1])
    naive || (b = min(b, N))

    iter_all = construct_iter_all(N, order)
    iter_order = [filter(x -> sum(x) == m, iter_all) for m in 1:order]
    iter_μ = vcat(iter_order...)

    keys = Dict([iter => vcat([fill(i, n) for (i, n) in enumerate(iter)]...) for iter in iter_μ])
    μ = Dict([iter => Array{Float64}(undef, no_t_pts) for iter in iter_μ])

    for t_pt in 1:no_t_pts

        tslice = componentwise_vectors_timestep(sol, t_pt)
        tslice = hcat(tslice...) / 1

        for m in 1:order
            data = Array(f_alg(tslice, m, b...))
            for iter in iter_order[m]
                μ[iter][t_pt] = data[keys[iter]...]
            end
        end

    end

    return μ

end

"""
    get_central_moments(sol::EnsembleSolution, order::Int; naive::Bool=true, b::Int=2)

Given an `EnsembleSolution` of
[DifferentialEquations ensemble simulation](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Performing-an-Ensemble-Simulation),
return a Dictionary of central moment estimates computed up to the specified `order`
at each time step. See the notes of [`get_raw_moments`](@ref) function for more information.
"""
function get_central_moments(sol::EnsembleSolution, order::Int; naive::Bool = true, b::Int = 2)

    if naive
        f_alg = naivemoment
        b = ()
    else
        f_alg = moment
    end

    no_t_pts = length(sol.u[1].u)
    N = length(sol.u[1].u[1])
    naive || (b = min(b, N))

    iter_all = construct_iter_all(N, order)
    iter_order = [filter(x -> sum(x) == m, iter_all) for m in 1:order]
    iter_M = filter(x -> sum(x) > 1, iter_all)

    keys = Dict([iter => vcat([fill(i, n) for (i, n) in enumerate(iter)]...) for iter in iter_M])
    M = Dict([iter => Array{Float64}(undef, no_t_pts) for iter in iter_M])

    for t_pt in 1:no_t_pts
        tslice = componentwise_vectors_timestep(sol, t_pt)
        tslice = hcat(tslice...) / 1
        tslice = tslice .- sum(tslice, dims = 1) / size(tslice, 1)

        for m in 2:order
            data = Array(f_alg(tslice, m, b...))
            for iter in iter_order[m]
                M[iter][t_pt] = data[keys[iter]...]
            end
        end
    end

    return M

end

"""
    get_cumulants(sol::EnsembleSolution, order::Int; naive::Bool=true, b::Int=2)

Given an `EnsembleSolution` of
[DifferentialEquations ensemble simulation](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Performing-an-Ensemble-Simulation),
return a Dictionary of cumulant estimates computed up to the specified `order`
at each time step. See the notes of [`get_raw_moments`](@ref) function for more information.
"""
function get_cumulants(sol::EnsembleSolution, order::Int; naive::Bool = true, b::Int = 2)

    no_t_pts = length(sol.u[1].u)
    N = length(sol.u[1].u[1])
    naive || (b = min(b, N))

    iter_all = construct_iter_all(N, order)
    iter_order = [filter(x -> sum(x) == m, iter_all) for m in 1:order]
    iter_κ = vcat(iter_order...)

    keys = Dict([iter => vcat([fill(i, n) for (i, n) in enumerate(iter)]...) for iter in iter_κ])
    κ = Dict([iter => Array{Float64}(undef, no_t_pts) for iter in iter_κ])

    if naive

        for t_pt in 1:no_t_pts

            tslice = componentwise_vectors_timestep(sol, t_pt)
            tslice = hcat(tslice...) / 1

            for m in 1:order
                data = Array(naivecumulant(tslice, m))
                for iter in iter_order[m]
                    κ[iter][t_pt] = data[keys[iter]...]
                end
            end

        end

    else

        for t_pt in 1:no_t_pts

            tslice = componentwise_vectors_timestep(sol, t_pt)
            tslice = hcat(tslice...) / 1
            κ_tensor = cumulants(tslice, order, b)

            for m in 1:order

                data = Array(κ_tensor[m])

                for iter in iter_order[m]
                    κ[iter][t_pt] = data[keys[iter]...]
                end

            end

        end

    end

    return κ

end


# ⟨∏ᵢ (nᵢ - cᵢ)^kᵢ⟩ over the distribution p, with p[n₁+1, n₂+1, …] = P(n₁, n₂, …).
# Also a function barrier: the number of species is not inferrable from the solution.
function fsp_expectation(p::AbstractArray{<:Any, N}, k::NTuple{N, Integer}, c::NTuple{N, Real}) where {N}
    powers = ntuple(i -> (float.(0:(size(p, i) - 1)) .- c[i]) .^ k[i], N)
    total = zero(eltype(p)) * zero(eltype(first(powers)))
    for I in CartesianIndices(p)
        total += prod(ntuple(d -> powers[d][I[d]], Val(N))) * p[I]
    end
    return total
end

# one species: the table would be as large as p itself
function fsp_expectation(p::AbstractVector, k::Tuple{Integer}, c::Tuple{Real})
    total = zero(eltype(p)) * zero(float(eltype(c)))
    for (n, pₙ) in zip(0:(length(p) - 1), p)
        total += (float(n) - only(c))^only(k) * pₙ
    end
    return total
end

"""
    get_moments_FSP(sol::ODESolution, order::Int, moment_type::String)

Given an `ODESolution` obtained using [FiniteStateProjection.jl](https://github.com/kaandocal/FiniteStateProjection.jl),
return a Dictionary of moments computed up to the specified `order` at each time step.
Here, `moment_type` specifies the type of moments to be computed: available options are `raw`,
`central` or `cumulant`.

# Notes
- The `ODESolution` represents the time-evolution of the probability density function
  that is the solution of the Chemical Master Equation approximated using Finite State Projection
  algorithms. See the documentation of [FiniteStateProjection.jl](https://github.com/kaandocal/FiniteStateProjection.jl)
  for more information.
"""
function get_moments_FSP(sol::ODESolution, order::Int, moment_type::String)

    moment_type in ("raw", "central", "cumulant") ||
        throw(ArgumentError("Moment type " * moment_type * " does not exist"))

    state_space = size(sol)[1:(end - 1)]
    N = length(state_space)
    no_t_pts = length(sol.u)

    iter_moments = construct_iter_all(N, order)[2:end]
    moments = Dict([iter => Array{Float64}(undef, no_t_pts) for iter in iter_moments])

    origin = ntuple(_ -> 0.0, N)

    if moment_type == "raw"
        for t_pt in 1:no_t_pts
            tslice = sol.u[t_pt]
            for μ_ind in iter_moments
                moments[μ_ind][t_pt] = fsp_expectation(tslice, μ_ind, origin)
            end
        end
    else
        iter_1 = filter(x -> sum(x) == 1, iter_moments)
        M = Dict{NTuple{N, Int}, Float64}()
        M[Tuple(zeros(Int, N))] = 1.0

        for t_pt in 1:no_t_pts
            tslice = sol.u[t_pt]
            # compute central moments directly
            m = ntuple(i -> fsp_expectation(tslice, ntuple(==(i), N), origin), N)
            for M_ind in iter_moments
                M[M_ind] = fsp_expectation(tslice, M_ind, m)
            end
            for iter in iter_1
                M[iter] = 0.0
            end

            # cumulants of order ≥ 2 do not depend on the mean
            moment_temp = moment_type == "central" ? M : cumulants_to_raw_moments(N, order; μ = M)
            for iter in iter_moments
                moments[iter][t_pt] = moment_temp[iter]
            end
            if moment_type == "cumulant"
                for iter in iter_1
                    moments[iter][t_pt] = m[findfirst(isone, iter)]
                end
            end
        end
    end

    return moments

end


"""
    deterministic_IC(u0map, sys::MomentEquations)

Given the initial molecule numbers and the corresponding moment equations,
return a mapping of each moment to its initial value under deterministic initial conditions.

# Notes
- The means are set to initial molecule numbers (as they take the values specified in
  `u0map` with probability one). The higher order raw moments are products of the corresponding
  powers of the means whereas the higher order central moments are simply zero.
- Similarly to [Catalyst.jl](https://docs.sciml.ai/Catalyst/stable/introduction_to_catalyst/introduction_to_catalyst/#introduction_to_catalyst_massaction_ode),
  the initial condition mapping referring to the corresponding chemical species
  can be defined using either symbolic variables (from ModelingToolkit) or Julia `Symbol`s .
- If `u0map` is simply a vector of numerical values, the ordering of its elements must be
  consistent with the ordering of species in the corresponding moment equations (can be checked with the
  [`Catalyst.speciesmap`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.speciesmap) function).
- As higher-order moment functions under log-normal, gamma, derivative matching and
  the conditional closures involve moments raised to negative powers, setting initial
  molecule numbers of certain species to *zeros* will result in NaN errors when solving
  the ODEs (the specifics depend on the system at hand).
"""
deterministic_IC(u0map::Union{AbstractDict, Tuple}, sys::MomentEquations) = deterministic_IC(collect(u0map), sys)

function deterministic_IC(u0map::AbstractArray{<:Pair}, sys::MomentEquations)
    species_u0 = getname.(first.(u0map))
    inds_u0 = sortperm(species_u0)
    species_u0 = species_u0[inds_u0]

    smap = collect(speciesmap(sys))
    species_sys = getname.(first.(smap))
    inds_sys = sortperm(species_sys)
    species_sys = species_sys[inds_sys]

    isequal(species_u0, species_sys) ||
        throw(ArgumentError("The passed IC vector is inconsistent with the species in the system"))

    vals_u0 = last.(u0map)[inds_u0]
    idx_sys = last.(smap)[inds_sys]
    u0 = vals_u0[sortperm(idx_sys)]

    return deterministic_IC(u0, sys)
end

function deterministic_IC(u0::AbstractVector{<:Real}, eqs::MomentEquations)

    sys = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    N = sys.N
    N == length(u0) ||
        throw(ArgumentError("The passed IC vector is inconsistent with the species in the system"))

    μ_map = [sys.μ[iter] => u0[i] for (i, iter) in enumerate(sys.iter_1)]

    vars = unknowns(eqs)
    no_states = length(vars)
    if sys isa CentralMomentEquations
        moment_map = [vars[i] => 0.0 for i in (N + 1):no_states]
    else
        reverse_μ = Dict(μ => iter for (iter, μ) in sys.μ)
        moment_map = [vars[i] => prod(float.(u0) .^ reverse_μ[vars[i]]) for i in (N + 1):no_states]
    end

    return vcat(μ_map, moment_map)

end

# Make the variable dependence on the time variable `iv` implicit
# (`μ₁₀(t)` → `μ₁₀`) and drop the .0 of whole numbers (`2.0` → `2`).
function format_expr(expr, bare)
    return replace(string(substitute(expr, bare)), r"(?<=\d)\.0(?!\d)" => "")
end

# Map moment variables as μ₁₀(t) → μ₁₀ for printing
bare_moments(eqs::MomentEquations) = Dict(v => Symbolics.variable(getname(v)) for v in moment_vars(eqs))

# Pair moment name => formatted right-hand side of its equation
function moment_eq_strings(eqs::MomentEquations)
    moments, bare = moment_vars(eqs), bare_moments(eqs)
    return [
        getname(derivative_variable(eq.lhs)) => format_expr(collect_moments(eq.rhs, moments), bare) for eq in get_eqs(eqs)
    ]
end

# Pair closed moment name => formatted closure
function closure_strings(eqs::ClosedMomentEquations, format_all::Bool)
    closure = get_closure(eqs)
    if format_all
        iter = keys(closure)
    else
        # Closed moments used in the open equations
        open_vars = rhs_variables(eqs.open_eqs)
        iter = filter(m -> any(isequal(m), open_vars), collect(keys(closure)))
    end
    moments, bare = moment_vars(eqs), bare_moments(eqs)
    return [getname(m) => format_expr(collect_moments(closure[m], moments), bare) for m in iter]
end

# Replace the moment names in s by their printed form in the chosen notation
function rename_moments(s::String, displays)
    isempty(displays) && return s
    pattern = Regex("(?<![\\p{L}_₀-₉])(" * join(string.(keys(displays)), "|") * ")(?![\\p{L}\\p{N}_])")
    return replace(s, pattern => m -> displays[Symbol(m)])
end

"""
    format_moment_eqs(eqs::MomentEquations; notation = "species")

Given `MomentEquations`, return an array of formatted strings representing
each ODE that can be visualised using [Latexify](https://github.com/korsbo/Latexify.jl).
Although Latexify can be applied directly on
[`ModelingToolkit.System`](https://docs.sciml.ai/ModelingToolkit/stable/API/System/) (accessed by `get_odes(eqs)`),
`format_moment_eqs` prettifies the output.

# Notes
- `notation = "species"` writes raw moments as `⟨X²Y⟩` and central moments as `M[X², Y]`;
  `notation = "multi-index"` writes them by their variable names, `μ₂₁` and `M₂₁`, whose
  indices follow the species order of `speciesmap(eqs)`.
"""
function format_moment_eqs(eqs::MomentEquations; notation::AbstractString = "species")
    displays = moment_displays(eqs, notation, false)
    d_iv = "/d" * string(get_iv(eqs)) * " = "
    return [
        "d" * displays[name] * d_iv * rename_moments(rhs, displays) for (name, rhs) in moment_eq_strings(eqs)
    ]
end

"""
    format_closure(eqs::ClosedMomentEquations; format_all = false, notation = "species")

Given [`ClosedMomentEquations`](@ref), return an array of formatted strings
representing closure functions for each higher order moment. The symbolic
expressions are formatted similarly to [`format_moment_eqs`](@ref) and can
be visualised using [Latexify](https://github.com/korsbo/Latexify.jl).

# Notes
- `format_all` specifies whether all higher-order moments (`format_all = true`)
  or only those encountered in the moment ODEs specifically (`format_all = false`,
  the default option) will be returned.
- `notation` is as in [`format_moment_eqs`](@ref).
"""
function format_closure(eqs::ClosedMomentEquations; format_all::Bool = false, notation::AbstractString = "species")
    displays = moment_displays(eqs, notation, false)
    return [displays[name] * " = " * rename_moments(rhs, displays) for (name, rhs) in closure_strings(eqs, format_all)]
end

# Helpers that rewrite the parsed formatted equations for display, e.g.
# `a + (-b)/c` → `a - b/c`, `a + b*(-c)` → `a - b*c` and `a + (-b - c)*x` → `a - (b + c)*x`.
# NOTE: SymbolicUtils keeps the former in its expressions, so we can only do this after parsing
iscallto(x, f) = iscall(x) && operation(x) === f
isunaryminus(x) = iscallto(x, :-) && arity(x) == 1
isbinaryminus(x) = iscallto(x, :-) && arity(x) == 2
issumexpr(x) = iscallto(x, :+) || isbinaryminus(x)
# Join the arguments with the operator op, or return the only argument
joincall(op, args) = length(args) == 1 ? only(args) : Expr(:call, op, args...)

# Flatten additions and negations into signed summands (neg, term) with x = Σ (-1)^neg * term
function sum_terms!(terms, x, neg = false)
    if iscallto(x, :+)
        for a in arguments(x)
            sum_terms!(terms, a, neg)
        end
    elseif isbinaryminus(x)
        a, b = arguments(x)
        sum_terms!(terms, a, neg)
        sum_terms!(terms, b, !neg)
    elseif isunaryminus(x)
        sum_terms!(terms, only(arguments(x)), !neg)
    else
        push!(terms, (neg, x))
    end
    return terms
end
sum_terms(x) = sum_terms!(Tuple{Bool, Any}[], x)

# Signed summands as in sum_terms, with the sign of each summand also taken out of its factors
function signed_terms(x)
    return map(sum_terms(x)) do (neg, t)
        n, a = split_sign(t)
        return (neg ⊻ n, a) # ⊻ is XOR
    end
end

# Return (neg, a) with t = (-1)^neg * a, taking minus signs out of numbers, negations, products,
# fractions (`/` and `//`) and sums whose terms are all negative, but not out of powers or other
# functions.
function split_sign(t)
    t isa Real && return t < 0 ? (true, -t) : (false, t)
    t isa Expr || return false, t # only explicit signs (symbols are never negative)
    if isunaryminus(t)
        neg, a = split_sign(only(arguments(t)))
        return !neg, a # nested minuses cancel
    elseif iscallto(t, :*)
        neg, changed, factors = false, false, Any[]
        for f in arguments(t)
            n, a = split_sign(f)
            neg ⊻= n
            changed |= a !== f # a === f implies n == false, so this also catches signs
            a isa Real && isone(a) || push!(factors, a) # drop factors of 1, e.g. the one left by -1
        end
        changed || return false, t
        return neg, (isempty(factors) ? 1 : joincall(:*, factors))
    elseif (iscallto(t, :/) || iscallto(t, ://)) && arity(t) == 2 # `//`: rationals, e.g. (-1//2)*a
        num, den = arguments(t)
        n1, a = split_sign(num)
        n2, b = split_sign(den)
        a === num && b === den && return false, t
        return n1 ⊻ n2, Expr(:call, operation(t), a, b)
    elseif issumexpr(t)
        terms = signed_terms(t)
        all(first, terms) || return false, t
        return true, joincall(:+, last.(terms))
    end
    return false, t # if nothing changes, a is t itself, so the `===` checks above detect changes
end

# Rewrite an expression for display as a flat sum `a + -b + ...`, which Latexify renders as
# `a - b + ...`, with the sign of each term taken out of its factors and fractions.
function tidy_signs(ex)
    ex isa Expr || return ex
    ex.head === :call || return Expr(ex.head, map(tidy_signs, ex.args)...)
    return joincall(:+, tidy_terms!(Any[], ex))
end

# Append the tidied signed terms of (-1)^neg * x to out
function tidy_terms!(out, x, neg = false)
    for (n, a) in signed_terms(x)
        sign = neg ⊻ n
        if issumexpr(a) # a sum exposed by taking out a sign, e.g. `b + c` from `-1*(b + c)`
            tidy_terms!(out, a, sign)
        else
            push!(out, tidy_term(sign, a))
        end
    end
    return out
end

# Tidy the subexpressions of an unsigned term a and restore its sign
function tidy_term(neg, a)
    a = a isa Expr ? Expr(a.head, map(tidy_signs, a.args)...) : a
    return neg ? Expr(:call, :-, a) : a
end

# Replace the moment names in the parsed expression ex by their LaTeX displays
function swap_moments(ex, displays, used)
    if ex isa Symbol && haskey(displays, ex)
        push!(used, ex) # record the used moments
        return displays[ex]
    end
    return ex isa Expr ? Expr(ex.head, (swap_moments(a, displays, used) for a in ex.args)...) : ex
end

# Format LaTeX output
latex_rhs(rhs, displays, used) = swap_moments(tidy_signs(Meta.parse(rhs)), displays, used)

function default_moment_type(eqs::MomentEquations)
    open_eqs = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    return open_eqs isa CentralMomentEquations ? :central : :raw
end

# Row of the LaTeX output for a moment given by a monomial or an index tuple: its display and
# its expression in the variables of eqs, or its variable name if it is a variable of eqs
function moment_row(eqs::MomentEquations, moment, moment_type::Symbol, notation, displays, used)
    i = moment_index(eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs, moment)
    sum(i) == 0 && throw(ArgumentError("expected a moment of order at least one, got $moment"))
    expr = lookup_moment(eqs, moment, moment_type)
    names = species_names(eqs, true)
    display_in(notation) = moment_display(
        i, moment_type, names, notation, true; tuples = index_tuples(eqs), separate = separate_species(eqs)
    )
    lhs = display_in(notation)
    rhs = latex_rhs(format_expr(collect_moments(expr, moment_vars(eqs)), bare_moments(eqs)), displays, used)
    # a variable of eqs is shown with its name in the other notation
    rhs == lhs && (rhs = display_in(notation == "species" ? "multi-index" : "species"))
    return lhs, rhs, moment_type
end

# Format LaTeX output: the moment equations, the closures, or the given moments
function latex_lines(
        eqs::MomentEquations, type, print_all::Bool, notation::AbstractString, definitions::Bool, moment_type
    )
    displays = moment_displays(eqs, notation, true)
    types = Dict(getname(v) => t for (v, _, t) in moment_entries(eqs))
    used = Set{Symbol}() # moments on the RHS
    if type === :equations
        d_iv = "}{d" * String(Latexify.latexify(getname(get_iv(eqs)); env = :raw)) * "}"
        rows = [
            ("\\frac{d" * displays[name] * d_iv, latex_rhs(rhs, displays, used), types[name])
                for (name, rhs) in moment_eq_strings(eqs)
        ]
    elseif type === :closure
        rows = [(displays[name], latex_rhs(rhs, displays, used), types[name]) for (name, rhs) in closure_strings(eqs, print_all)]
        isempty(rows) && throw(ArgumentError("no closed moments to display"))
    elseif type isa Symbol
        throw(ArgumentError("supported arguments are `:equations`, `:closure` or moments"))
    else
        moment_type = something(moment_type, default_moment_type(eqs))
        moments = type isa AbstractVector ? type : [type]
        rows = [moment_row(eqs, m, moment_type, notation, displays, used) for m in moments]
    end
    lines = Any[Expr(:(=), lhs, rhs) for (lhs, rhs, _) in rows]
    if definitions # define the moment symbol notation
        shown = union(Set(last.(rows)), (types[name] for name in used))
        append!(lines, Expr(:(=), lhs, rhs) for (lhs, rhs) in latex_definitions(eqs, notation, shown))
    end
    return lines
end

@latexrecipe function f(
        eqs::MomentEquations, type = :equations;
        print_all = false, notation = "species", definitions = false, moment_type = nothing
    )

    env --> :align
    starred --> true
    mult_symbol --> ""

    return latex_lines(eqs, type, print_all, notation, definitions, moment_type)

end
