module MomentClosureDistributionsExt

using Distributions: Geometric
using MomentClosure: MomentClosure, geometric_raw_moment

MomentClosure.resolve_moment(::Type{<:Geometric}, args, n) = geometric_raw_moment(args[1], n)

end
