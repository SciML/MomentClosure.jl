using SciMLTesting, MomentClosure, Test
using JET

# Catalyst.get_combinatoric_ratelaws is not a public accessor
# TODO: remove the exception once it is made public in Catalyst
run_qa(
    MomentClosure;
    ei_kwargs = (; all_qualified_accesses_are_public = (; ignore = (:get_combinatoric_ratelaws,)))
)
