# Moment references for indexing moment ODE problems and solutions.
# ODEProblem(eqs, …) stores eqs in the System metadata, so that
# indexing with raw_moment(X^2) is resolved as raw_moment(eqs, X^2).

struct MomentEquationsKey end

struct MomentRef
    monomial::BasicSymbolic
    moment_type::Symbol
    label::String
end

function MomentRef(monomial, moment_type::Symbol)
    m = value(monomial)
    factors = monomial_factors(m)
    (isnothing(factors) || isempty(factors) || !all(f -> SII.hasname(first(f)), factors)) && throw(
        ArgumentError("expected a monomial of order at least one, got $m")
    )
    # label with the species ordered by name, e.g. ⟨X²·Y⟩ or M[X², Y]
    named = sort([(string(getname(base)), e) for (base, e) in factors]; by = n -> (lowercase(first(n)), first(n)))
    label = moment_display(last.(named), moment_type, first.(named), "species", false)
    return MomentRef(m, moment_type, label)
end

Base.isequal(a::MomentRef, b::MomentRef) = a.moment_type === b.moment_type && isequal(a.monomial, b.monomial)
Base.hash(r::MomentRef, h::UInt) = hash(r.monomial, hash(r.moment_type, hash(:MomentRef, h)))
Base.show(io::IO, r::MomentRef) = print(io, r.label)

function stored_moment_equations(sys)
    eqs = getmetadata(sys, MomentEquationsKey, nothing)
    isnothing(eqs) && throw(
        ArgumentError(
            "moment references require ODEProblem(eqs::MomentEquations, …); " *
                "otherwise use raw_moment(eqs, monomial) or central_moment(eqs, monomial)"
        )
    )
    return eqs
end

resolve_ref(sys, r::MomentRef) = lookup_moment(stored_moment_equations(sys), r.monomial, r.moment_type)
resolve_ref(sys, refs) = map(r -> resolve_ref(sys, r), refs)

const MomentRefs = Union{MomentRef, AbstractVector{<:MomentRef}, Tuple{Vararg{MomentRef}}}

# SymbolicIndexingInterface: a reference is an observed quantity of the System. MTK's
# ObservedFunctionCache calls `observed` with keywords and caches the result by reference.
SII.symbolic_type(::Type{MomentRef}) = SII.ScalarSymbolic()
SII.hasname(::MomentRef) = true
SII.getname(r::MomentRef) = Symbol(r.label)
SII.is_variable(::System, ::MomentRef) = false
SII.is_observed(::System, ::MomentRef) = true
# a moment is a time series, also when it is constant
SII.get_all_timeseries_indexes(::System, ::MomentRefs) = Set([SII.ContinuousTimeseries()])
SII.observed(sys::System, refs::MomentRefs; kwargs...) = SII.observed(sys, resolve_ref(sys, refs); kwargs...)
