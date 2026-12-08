# Printing moments
# "species" notation: (2, 1) with species (X, Y) gives ⟨X²Y⟩ or M[X², Y];
# "multi-index" notation: (2, 1) gives μ₂₁ or M₂₁.

check_notation(notation::AbstractString) = notation in ("species", "multi-index") ||
    throw(ArgumentError("notation must be \"species\" or \"multi-index\", got \"$notation\""))

const SUPERSCRIPT_DIGITS = Dict(zip("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
superscript(n::Int) = map(c -> SUPERSCRIPT_DIGITS[c], string(n))

# Display of the raw or central moment with index tuple i
function moment_display(
        i, moment_type::Symbol, names, notation::AbstractString, latex::Bool;
        tuples::Bool = false, # write multi-indices as tuples, e.g. μ_{(1,10)}
        separate::Bool = true # separate the species in raw moments, e.g. ⟨A·B⟩
    )
    central = moment_type === :central
    if notation == "multi-index" # LaTeX only: plain text uses the variable names
        index = tuples ? "(" * join(i, ",") * ")" : join(i, " ")
        return (central ? "M" : "\\mu") * "_{$index}"
    end
    factors = [
        n == 1 ? name : (latex ? "$name^{$n}" : name * superscript(n)) for (name, n) in zip(names, i) if n > 0
    ]
    if central
        return latex ? "M_{" * join(factors, ",") * "}" : "M[" * join(factors, ", ") * "]"
    else
        sep = separate ? (latex ? " \\cdot " : "·") : (latex ? " " : "")
        return latex ? "\\langle " * join(factors, sep) * " \\rangle" : "⟨" * join(factors, sep) * "⟩"
    end
end

# Separate the species in raw moments unless every species name is a single letter
# (with species A, B and AB, ⟨AB⟩ would be ambiguous)
separate_species(eqs::MomentEquations) = !all(s -> occursin(r"^\p{L}[₀-₉]*$", string(getname(s))), ordered_species(eqs))

# Species names of eqs in the order of the index tuples
function species_names(eqs::MomentEquations, latex::Bool)
    return [latex ? String(Latexify.latexify(getname(s); env = :raw)) : string(getname(s)) for s in ordered_species(eqs)]
end

# Write multi-indices as tuples when an exponent can have two digits (μ_{(1,10)})
function index_tuples(eqs::MomentEquations)
    sys = eqs isa ClosedMomentEquations ? eqs.open_eqs : eqs
    return sys.N > 1 && sys.q_order > 9
end

# Display of each moment in the moment equations
function moment_displays(eqs::MomentEquations, notation::AbstractString, latex::Bool)
    check_notation(notation)
    names = species_names(eqs, latex)
    tuples, separate = index_tuples(eqs), separate_species(eqs)
    shown(v, i, moment_type) = !latex && notation == "multi-index" ? string(getname(v)) :
        moment_display(i, moment_type, names, notation, latex; tuples, separate)
    return Dict(getname(v) => shown(v, i, moment_type) for (v, i, moment_type) in moment_entries(eqs))
end

# Definitions of the moment symbol notation
function latex_definitions(eqs::MomentEquations, notation::AbstractString, types)
    names = species_names(eqs, true)
    exps = ["n_{$k}" for k in eachindex(names)]
    powers = ["$s^{$e}" for (s, e) in zip(names, exps)]
    centred = "\\langle " * join(("\\left( $s - \\langle $s \\rangle \\right)^{$e}" for (s, e) in zip(names, exps)), " ") * " \\rangle"
    lines = Pair{String, String}[]
    if notation == "multi-index"
        index = index_tuples(eqs) ? "(" * join(exps, ",") * ")" : join(exps, " ")
        sep = separate_species(eqs) ? " \\cdot " : " "
        :raw in types && push!(lines, "\\mu_{$index}" => "\\langle " * join(powers, sep) * " \\rangle")
        :central in types && push!(lines, "M_{$index}" => centred)
    elseif :central in types
        push!(lines, "M_{" * join(powers, ",") * "}" => centred)
    end
    return lines
end
