using SciMLTesting, MomentClosure, Test
using JET

run_qa(MomentClosure)

@testset "FSP expectation inference" begin
    JET.@test_opt target_modules = (MomentClosure,) MomentClosure.fsp_expectation(rand(3, 4), (1, 2), (0.0, 0.0))
    JET.@test_opt target_modules = (MomentClosure,) MomentClosure.fsp_expectation(rand(3), (1,), (0.0,))
end
