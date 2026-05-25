using LinearAlgebra
using TensorKit
using MPSKit
using MPSKitModels
using BenchmarkTools

const N = 20
const D = 30
const sweeps = 1

# U(1)-symmetric spin-1/2 space.
# Charges are ±1 here, representing twice Sᶻ.
phys = U1Space(1//2 => 1, -1//2 => 1)

# Virtual space: total U(1) charge sectors.
# Increase/decrease qmax and degeneracies to tune effective χ.
qmax = 6
virt = U1Space(
    -3 => 2,
    -5//2 => 2,
    -2 => 3,
    -3//2 => 3,
    -1 => 4,
    -1//2 => 4,
     0 => 5,
     1//2 => 4,
     1 => 4,
     3//2 => 3,
     2 => 3,
     5//2 => 2,
     3 => 2,
)

# Heisenberg Hamiltonian from model library.
chain = FiniteChain(N)
H = heisenberg_XXX(U1Irrep, chain; spin=1//2)

# Random finite MPS with U(1) physical and virtual spaces.
ψ = FiniteMPS(N, phys, virt)

# Warmup
find_groundstate!(ψ, H, DMRG(; maxiter=1))
E = expectation_value(ψ, H)

println("warmup E = ", real(E))
println("warmup E/bond = ", real(E) / (N - 1))

ψ = FiniteMPS(N, phys, virt)

println("\n=== MPSKit U(1) timing ===")
t = @elapsed begin
    find_groundstate!(ψ, H, DMRG(; maxiter=sweeps))
end

E = expectation_value(ψ, H)

println("time = ", t)
println("E = ", real(E))
println("E/bond = ", real(E) / (N - 1))
println("E/site = ", real(E) / N)
# println("max virtual dim = ", maximum(dim, virtualspace(ψ, i) for i in 1:N-1))