using LinearAlgebra
using Random
using TensorKit
using MPSKit
using BenchmarkTools

# Z2-symmetric MPSKit benchmark.
#
# This intentionally uses a random Z2-invariant nearest-neighbour Hamiltonian,
# not Heisenberg. The point is to benchmark TensorKit/MPSKit's symmetry machinery
# against your RepZ2 path without relying on model-library constructors.
#
# Config from PowerShell:
#   $env:N="20"; $env:D0="16"; $env:D1="16"; $env:SWEEPS="1"
#   julia .\bench_mpskit_random_z2.jl

const N      = parse(Int, get(ENV, "N", "20"))
const D0     = parse(Int, get(ENV, "D0", "16"))
const D1     = parse(Int, get(ENV, "D1", "16"))
const SWEEPS = parse(Int, get(ENV, "SWEEPS", "1"))
const SEED   = parse(Int, get(ENV, "SEED", "1234"))

Random.seed!(SEED)

phys = Z2Space(0 => 1, 1 => 1)
virt = Z2Space(0 => D0, 1 => D1)

# Random Z2-equivariant two-site term h : phys⊗phys -> phys⊗phys.
# TensorKit only stores symmetry-allowed blocks.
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
        println("symmetry = Z2")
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
