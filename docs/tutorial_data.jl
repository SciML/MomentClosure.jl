# Helpers for tutorials with long simulations (included in hidden `@setup` blocks).
#
# A normal docs build runs a minimal version of these simulations, so that the tutorial
# code is still executed, and then replaces the results with pre-saved long runs. Building
# with `DOCS_FULL=true` runs the full simulations and overwrites the stored results in
# `docs/tutorial_data/`.

const DOCS_FULL = get(ENV, "DOCS_FULL", "false") == "true"
const DOCS_DATA = joinpath(@__DIR__, "tutorial_data")

as_table(x::AbstractVector{<:Real}) = reshape(collect(x), :, 1) # Store a vector in a column
as_table(x::AbstractVector{<:AbstractVector{<:Real}}) = reduce(vcat, permutedims.(x)) # Store a vector of vectors in rows
as_table(x) = hcat(x.t, reduce(vcat, permutedims.(x.u))) # Store a time series in rows [t, u...]

# Store integer samples of several components as [component, value, count]
function count_table(x)
    all(isinteger, Iterators.flatten(x)) || error("only integer-valued samples can be stored as counts")
    rows = [[j, v, count(==(v), xj)] for (j, xj) in enumerate(x) for v in sort(unique(xj))]
    return permutedims(reduce(hcat, rows))
end
from_counts(M) = [reduce(vcat, [fill(r[2], Int(r[3])) for r in eachrow(M) if r[1] == j]) for j in 1:Int(maximum(M[:, 1]))]

write_table(file, M) = open(io -> foreach(r -> println(io, join(r, ',')), eachrow(M)), file, "w")
read_table(file) = reduce(vcat, [permutedims(parse.(Float64, split(l, ','))) for l in eachline(file)])

"""
    docs_data(name, x; counts = false)

In a full build, store `x` as `docs/tutorial_data/name.csv` and return it. Otherwise,
return the stored values.
"""
function docs_data(name, x; counts = false)
    file = joinpath(DOCS_DATA, name * ".csv")
    if DOCS_FULL
        mkpath(DOCS_DATA)
        write_table(file, counts ? count_table(x) : as_table(x))
        return x
    end
    M = read_table(file)
    counts && return from_counts(M) # use stored counts
    x isa AbstractVector{<:Real} && return M[:, 1]
    x isa AbstractVector{<:AbstractVector} && return [M[i, :] for i in axes(M, 1)]
    size(M, 1) == length(x.t) && M[:, 1] ≈ x.t ||
        error("stored $name was computed on a different time grid; rebuild the docs with DOCS_FULL=true")
    foreach(i -> x.u[i] .= M[i, 2:end], eachindex(x.u))
    return x
end
