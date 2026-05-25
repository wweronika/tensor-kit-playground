using LinearAlgebra
using TensorKit
using MPSKit
using BenchmarkTools

const N = 20
const D = 30
const sweeps = 1

# Physical spin-1/2 space without symmetry
phys = fill(ComplexSpace(2), N)

# Operators
sx = TensorMap(ComplexF64[0 1; 1 0] ./ 2, ComplexSpace(2), ComplexSpace(2))
sy = TensorMap(ComplexF64[0 -im; im 0] ./ 2, ComplexSpace(2), ComplexSpace(2))
sz = TensorMap(ComplexF64[1 0; 0 -1] ./ 2, ComplexSpace(2), ComplexSpace(2))

H =
    FiniteMPOHamiltonian(phys, ((i, i+1) => sx ⊗ sx for i in 1:N-1)) +
    FiniteMPOHamiltonian(phys, ((i, i+1) => sy ⊗ sy for i in 1:N-1)) +
    FiniteMPOHamiltonian(phys, ((i, i+1) => sz ⊗ sz for i in 1:N-1))

ψ = FiniteMPS(N, ComplexSpace(2), ComplexSpace(D))

# warmup
find_groundstate!(ψ, H, DMRG(; maxiter=1))
E = expectation_value(ψ, H)

println("warmup E = ", real(E))
println("warmup E/bond = ", real(E) / (N - 1))

ψ = FiniteMPS(N, ComplexSpace(2), ComplexSpace(D))

println("\n=== MPSKit no symmetry timing ===")
t = @elapsed begin
    find_groundstate!(ψ, H, DMRG(; maxiter=sweeps))
end

E = expectation_value(ψ, H)

println("time = ", t)
println("E = ", real(E))
println("E/bond = ", real(E) / (N - 1))
println("E/site = ", real(E) / N)