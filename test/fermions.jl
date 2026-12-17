module TestFermions
using ..TestSetup
using Test
using MPSKit
using MPSKitModels
using MPSKitLEMPO
using TensorKit

# Closing an environment loop on fermionic (FermionParity-graded) bonds needs the planar
# (supertrace) contraction; a LEMPO with a vanishing link function must then reproduce the
# plain MPO exactly, and a constant link function must shift the energy per link.
@testset "Fermionic LEMPO: zero/constant link function vs plain MPO" begin
    N = 2
    lat = InfiniteChain(2)
    H = @mpoham sum(-0.5im * (staggered_c⁺cN(k, N, isodd_site(i), isodd_site(j)){i,j} -
                              staggered_c⁺cN(k, N, isodd_site(i), isodd_site(j))'{i,j}) +
                    0.3 * (isodd_site(i) ? -1 : 1) * staggered_c⁺cN(k, N, isodd_site(i)){i}
                    for k in 1:N, (i, j) in nearest_neighbours(lat))
    H0 = InfiniteLEMPOHamiltonian(H, fill(r -> 0.0, 2))
    Hc = InfiniteLEMPOHamiltonian(H, fill(r -> 0.25, 2))

    V = Vect[FermionParity ⊠ U1Irrep]((isodd(q), q) => 3 for q in -2:2)
    ψ₀ = InfiniteMPS(physicalspace(H), fill(V, 2))
    alg = VUMPS(; tol=1e-10, verbosity=0, maxiter=300)
    ψ, envs = find_groundstate(ψ₀, H, alg)
    ψL, envsL = find_groundstate(ψ₀, H0, alg)

    E = expectation_value(ψ, H, envs)
    @test expectation_value(ψ, H0) ≈ E
    @test expectation_value(ψ, Hc) ≈ E + 2 * 0.25
    @test expectation_value(ψL, H0, envsL) ≈ E atol = 1e-8

    sec = FermionParity(0) ⊠ U1Irrep(0)
    e1, = excitations(H, QuasiparticleAnsatz(), 0.0, ψ; num=2, sector=sec)
    e2, = excitations(H0, QuasiparticleAnsatz(), 0.0, ψ; num=2, sector=sec)
    e3, = excitations(Hc, QuasiparticleAnsatz(), 0.0, ψ; num=2, sector=sec)
    # the Krylov eigensolver may return more than `num` converged eigenvalues (sorted,
    # lowest first), so compare the lowest `num` of each
    @test real(e1[1:2]) ≈ real(e2[1:2]) atol = 1e-6
    @test real(e1[1:2]) ≈ real(e3[1:2]) atol = 1e-6
end

end
