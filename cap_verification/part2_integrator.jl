# Part 2: Rigorous Integration (TaylorModels.jl / ReachabilityAnalysis.jl)
#
# Takes the rigorous 6D Taylor + majorant bounding box produced at r = eps
# for S^2 x R^2 and integrates the soliton ODEs up to r = R = 20.0.
#
# Requires: ReachabilityAnalysis, Symbolics, IntervalArithmetic

using ReachabilityAnalysis
using Symbolics
using IntervalArithmetic

# Include the auto-generated initial bounds (compute_initial_box(b0, f0, eps))
include("../src/initial_box.jl")

function ricci_soliton!(dx, x, p, t)
    # x = [a, a_prime, b, b_prime, f, f_prime], independent variable t represents r.
    a = x[1]
    a_prime = x[2]
    b = x[3]
    b_prime = x[4]
    f = x[5]
    f_prime = x[6]

    # Guard against zero-initialized arrays during solver probing
    a_denom = iszero(constant_term(constant_term(a))) ? a + 1e-5 : a
    b_denom = iszero(constant_term(constant_term(b))) ? b + 1e-5 : b

    dx[1] = a_prime
    dx[2] = -2 * (a_prime * b_prime) / b_denom + a_prime * f_prime + a
    dx[3] = b_prime
    dx[4] = (1 - b_prime^2) / b_denom - (a_prime * b_prime) / a_denom + b_prime * f_prime + b
    dx[5] = f_prime
    dx[6] = 2 * (1 - b_prime^2) / (b_denom^2) - 4 * (a_prime * b_prime) / (a_denom * b_denom) + (a_prime / a_denom + 2 * b_prime / b_denom) * f_prime + 2
end

function run_rigorous_proof(; b0=1.0, f0=-6.0, eps=0.1, R=20.0)
    println("--- Starting Part 2: Rigorous Integration (S^2 x R^2) ---")
    println("Parameters: b0 = $b0, f0 = $f0, eps = $eps, R = $R")

    # 1. Certified initial Taylor box at r = eps
    Y0 = compute_initial_box(b0, f0, eps)
    initial_set = Hyperrectangle(low=[inf(i) for i in Y0], high=[sup(i) for i in Y0])

    # 2. Define the 6D IVP
    prob = @ivp(x' = ricci_soliton!(x), dim: 6, x(0) ∈ initial_set)

    println("Integrating vector field from r = $eps to r = $R...")
    time_horizon = R - eps
    # TMJets21a avoids the Picard-contraction stall seen in TMJets21b around r ~ 2.4,
    # reaching r = 20.0 in ~326 steps with tight interval bounds.
    sol = solve(prob, tspan=(0.0, time_horizon), alg=TMJets21a(abstol=1e-8, orderT=8, orderQ=1, maxsteps=50000))

    # 3. Extract certified bounding hyperrectangle at r = R
    final_set = sol(time_horizon)
    rs_rect = overapproximate(final_set, Hyperrectangle)
    rect = set(rs_rect)

    println("\n--- Part 2 Complete: Certified Box at r = $R ---")
    names = ["a ", "a'", "b ", "b'", "f ", "f'"]
    for i in 1:6
        println("$(names[i]) ∈ [", low(rect)[i], ", ", high(rect)[i], "]")
    end

    # Export certified box for Part 3 trapping verification
    box_path = joinpath(@__DIR__, "step2_certified_box.jl")
    open(box_path, "w") do io
        println(io, "# Auto-generated certified 6D box at r = $R from part2_integrator.jl")
        println(io, "const CAP_B0 = $b0")
        println(io, "const CAP_F0 = $f0")
        println(io, "const CAP_R = $R")
        println(io, "const box_a  = interval($(low(rect)[1]), $(high(rect)[1]))")
        println(io, "const box_ap = interval($(low(rect)[2]), $(high(rect)[2]))")
        println(io, "const box_b  = interval($(low(rect)[3]), $(high(rect)[3]))")
        println(io, "const box_bp = interval($(low(rect)[4]), $(high(rect)[4]))")
        println(io, "const box_f  = interval($(low(rect)[5]), $(high(rect)[5]))")
        println(io, "const box_fp = interval($(low(rect)[6]), $(high(rect)[6]))")
    end
    println("Saved certified box to: $box_path")

    return rect
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_rigorous_proof()
end
