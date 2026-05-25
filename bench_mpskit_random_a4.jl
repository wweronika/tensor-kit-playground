using LinearAlgebra
using Random
using TensorKit
using MPSKit
using BenchmarkTools

# A4-symmetric MPSKit benchmark.
#
# This uses a random A4-equivariant nearest-neighbour Hamiltonian,
# h : phys⊗phys -> phys⊗phys.
#
# It is deliberately not Heisenberg. It is meant to benchmark TensorKit/MPSKit's
# non-Abelian/fusion-category machinery against your RepPsiA4 path.
#
# Config from PowerShell:
#   $env:N="20"; $env:D="4"; $env:SWEEPS="1"
#   julia .\bench_mpskit_random_a4.jl

const N      = parse(Int, get(ENV, "N", "20"))
const D      = parse(Int, get(ENV, "D", "4"))
const SWEEPS = parse(Int, get(ENV, "SWEEPS", "1"))
const SEED   = parse(Int, get(ENV, "SEED", "1234"))

Random.seed!(SEED)

function valid_a4_irreps()
    vals = A4Irrep[]

    # TensorKit's constructor details are intentionally probed here because
    # A4Irrep is less commonly used than U1/Z2 in examples.
    candidates = Any[
        0, 1, 2, 3, 4,
        "0", "1", "2", "3", "4",
        :trivial, :one, :onep, :onepp, :three,
    ]

    for x in candidates
        try
            push!(vals, A4Irrep(x))
        catch
        end
    end

    # remove duplicates while preserving order
    out = A4Irrep[]
    for s in vals
        if !(s in out)
            push!(out, s)
        end
    end

    return out
end

function make_a4_spaces()
    irreps = valid_a4_irreps()

    if length(irreps) >= 2
        # One copy of each discovered irrep in the physical space.
        phys = Vect[A4Irrep]((s => 1 for s in irreps)...)

        # D copies of each discovered irrep in the virtual space.
        virt = Vect[A4Irrep]((s => D for s in irreps)...)

        return phys, virt, irreps
    end

    # Fallback: many TensorKit sectortypes allow integer keys to be converted
    # by Vect[I](pairs...). Try a few likely A4 label conventions.
    candidate_pairsets = [
        Any[0 => 1, 1 => 1, 2 => 1, 3 => 1],
        Any[1 => 1, 2 => 1, 3 => 1, 4 => 1],
        Any[0 => 1, 1 => 1, 2 => 1],
        Any[1 => 1, 2 => 1, 3 => 1],
    ]

    for pairs in candidate_pairsets
        try
            phys = Vect[A4Irrep](pairs...)
            virt = Vect[A4Irrep](((p.first => D) for p in pairs)...)
            return phys, virt, collect(sectors(phys))
        catch
        end
    end

    error("""
Could not construct an A4Space/Vect[A4Irrep].

Run this in Julia and paste the output:
    using TensorKit
    @show methods(A4Irrep)
    @show names(TensorKit; all=true)

The Z2 benchmark should still work.
""")
end

phys, virt, irreps = make_a4_spaces()

# Random A4-equivariant two-site term h : phys⊗phys -> phys⊗phys.
# TensorKit stores only the symmetry-allowed fusion-tree blocks.
h2 = randn(ComplexF64, phys ⊗ phys, phys ⊗ phys)
h2 = 0.5 * (h2 + h2')

H = FiniteMPOHamiltonian(
    fill(phys, N),
    ((i, i + 1) => h2 for i in 1:N-1),
)

function run_once(; verbose=true)
    ψ = FiniteMPS(N, phys, virt)

    t = @elapsed begin
        find_groundstate!(ψ, H, DMRG(; maxiter=SWEEPS))
    end

    E = expectation_value(ψ, H)

    if verbose
        println("N        = ", N)
        println("symmetry = A4")
        println("irreps   = ", irreps)
        println("phys     = ", phys, "  dim=", dim(phys))
        println("virt     = ", virt, "  dim=", dim(virt))
        println("sweeps   = ", SWEEPS)
        println("time     = ", t)
        println("E        = ", real(E))
        println("E/bond   = ", real(E) / (N - 1))
        println("E/site   = ", real(E) / N)
    end

    return t, real(E)
end

println("=== warmup ===")
run_once(verbose=true)

println("\n=== timed ===")
t, E = run_once(verbose=true)

println("\n=== @btime one full run ===")
@btime run_once(verbose=false)
