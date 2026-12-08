"""
    raw_moment(eqs::MomentEquations, moment)

Return the raw moment ``⟨X^{n_1} Y^{n_2} \\cdots⟩``, written in the variables of the moment
equations `eqs`. The `moment` is given by a monomial `X^n₁ * Y^n₂ * ⋯` or by an index `(n₁, n₂, …)`,
with the species ordered as in `speciesmap(eqs)`. This can be used to index a solution of `eqs`,
e.g. `sol[raw_moment(eqs, X^2)]`.

The result depends on how `eqs` represents the moment:
- an unknown of `eqs` is returned as it is;
- a raw moment of central moment equations is converted exactly;
- a moment eliminated by [`bernoulli_moment_eqs`](@ref) is replaced by its reduced form;
- in closed equations, a higher-order moment is replaced by the closure expression;
- in open equations, a higher-order moment is returned as a variable (see
  [`open_moments`](@ref)).

# Notes
- A moment above the expansion order `q_order` raises an `ArgumentError`.
- Indexing a solution with a constant, such as `raw_moment(eqs, 1)`, returns the constant.

# Example
```julia
using Catalyst, MomentClosure

rn = @reaction_network begin
    k, X + Y --> 0
    a, 0 --> X
    b, 0 --> Y
end
X, Y = species(rn)
eqs = moment_closure(generate_raw_moment_eqs(rn, 2), "normal")

raw_moment(eqs, X^2 * Y)    # normal closure of ⟨X²Y⟩
raw_moment(eqs, (2, 1))     # the same moment
central_moment(eqs, X * Y)  # covariance μ₁₁ - μ₁₀μ₀₁
```
"""
raw_moment(eqs::MomentEquations, moment) = lookup_moment(eqs, moment, :raw)

"""
    central_moment(eqs::MomentEquations, moment)

Return the central moment ``⟨(X - ⟨X⟩)^{n_1} (Y - ⟨Y⟩)^{n_2} \\cdots⟩``, written in the
variables of the moment equations `eqs`. The `moment` is given by a monomial
`X^n₁ * Y^n₂ * ⋯` or by an index `(n₁, n₂, …)`. See [`raw_moment`](@ref) for more details.
"""
central_moment(eqs::MomentEquations, moment) = lookup_moment(eqs, moment, :central)

"""
    raw_moment(monomial)

Return a reference to the raw moment given by `monomial = X^n₁ * Y^n₂ * ⋯` in the species.
A problem or solution built with `ODEProblem(eqs, …)` can be indexed with it, giving the same
values as `raw_moment(eqs, monomial)`, e.g. `sol[raw_moment(X^2)]` or
`sol(t; idxs = raw_moment(X^2))`.

# Notes
- Collections used as an index must contain only references, e.g.
  `[raw_moment(X^2), raw_moment(X)]` rather than `[raw_moment(X^2), μ₁₀]`.
- A constant moment gives a trajectory, e.g. `sol[central_moment(X)]` is zero at each saved time.
"""
raw_moment(monomial::Union{Num, BasicSymbolic}) = MomentRef(monomial, :raw)

"""
    central_moment(monomial)

Return a reference to the central moment given by `monomial = X^n₁ * Y^n₂ * ⋯` in the
species. See [`raw_moment`](@ref) for more details.
"""
central_moment(monomial::Union{Num, BasicSymbolic}) = MomentRef(monomial, :central)

function moment_index(eqs::MomentEquations, moment)
    species = value.(ordered_species(eqs))
    moment isa Tuple || return Tuple(monomial_powers(moment, species))
    (length(moment) == length(species) && all(n -> n isa Integer && n >= 0, moment)) || throw(
        ArgumentError("expected an index tuple of $(length(species)) non-negative integers, got $moment")
    )
    return Int.(moment)
end

function lookup_moment(eqs::MomentEquations, moment, moment_type::Symbol)
    moment_type in (:raw, :central) ||
        throw(ArgumentError("moment_type must be :raw or :central, got :$moment_type"))
    open_eqs = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    i = moment_index(open_eqs, moment)
    order = sum(i)
    order > open_eqs.q_order && throw(
        ArgumentError(
            "$moment is a moment of order $order, above the expansion order " *
                "q_order = $(open_eqs.q_order)"
        )
    )
    order == 0 && return Num(1) # Num ensures this will not be interpreted as an index
    if moment_type === :central
        order == 1 && return Num(0)
        open_eqs isa CentralMomentEquations && return Num(resolve_moment(eqs, open_eqs.M[i]))
        expr = raw_to_central_moment(i, open_eqs.μ, open_eqs.iter_1)
    else
        (open_eqs isa RawMomentEquations || order == 1) && return Num(resolve_moment(eqs, open_eqs.μ[i]))
        expr = central_to_raw_moment(i, open_eqs.M, open_eqs.μ, open_eqs.iter_1)
    end
    return Num(collect_moments(substitute(expr, eqs.resolved), moment_vars(open_eqs)))
end

# The expression that replaces moment m in the equations, or m itself
resolve_moment(eqs::MomentEquations, m) = get(eqs.resolved, value(m), value(m))

"""
    open_moments(eqs::MomentEquations)

Return the open higher-order moments present in the moment equations.
"""
open_moments(::ClosedMomentEquations) = Num[]
function open_moments(eqs::MomentEquations)
    used = rhs_variables(eqs)
    ms = eqs isa CentralMomentEquations ? eqs.M : eqs.μ
    return [Num(ms[i]) for i in eqs.iter_q if value(ms[i]) in used]
end

# Variables on the RHS of the moment equations
rhs_variables(eqs::MomentEquations) = mapreduce(eq -> Set(get_variables(eq.rhs)), union, get_eqs(eqs); init = Set{Any}())
