module TestQP
using ..TestSetup
using Test
using MPSKit
using MPSKitModels
using MPSKitLEMPO
using TensorKit
using LinearAlgebra: norm

@testset "QP: ZN gauge theory, link vs spin" begin
    for N in 2:3, L in 2:3
        g = -3 .+ PeriodicArray(rand(L))
        J = PeriodicArray(rand(L))
        h = PeriodicArray(rand(L))
        lat = InfiniteChain(L)

        H1 = @mpoham sum(J[i] * (ℤₙV⁺V(N){i,j} + ℤₙV⁺V(N)'{i,j}) + h[i] * (ℤₙU(N){i} + ℤₙU(N)'{i}) for (i, j) in nearest_neighbours(lat))
        HL = InfiniteLEMPOHamiltonian(H1, [r -> g[i] * ℤₙf(r) for i in 1:L])

        HS = @mpoham sum(g[i] * (ℂₙU(N){i} + ℂₙU(N)'{i}) + J[i] * (ℂₙV(N){i} + ℂₙV(N)'{i}) + h[i+1] * (ℂₙU(N)'{i} * ℂₙU(N){j} + ℂₙU(N){i} * ℂₙU(N)'{j}) for (i, j) in nearest_neighbours(lat))

        virtual_space = ZNSpace{N}(k => 2 for k in 1:N)
        ψ₀ = InfiniteMPS(physicalspace(HL), fill(virtual_space, length(HL)))
        ψ, _ = find_groundstate(ψ₀, HL, VUMPS(; verbosity=0, finalize=(iter, ψ, H, envs) -> changebonds(ψ, H, VUMPSSvdCut(; trscheme=truncerror(atol=1e-8)), envs), tol=1e-6))
        EL, _ = excitations(HL, QuasiparticleAnsatz(), 0, ψ; num=1)

        virtual_space = ℂ^(N * 2)
        ψ₀ = InfiniteMPS(physicalspace(HS), fill(virtual_space, length(HS)))
        ψ, _ = find_groundstate(ψ₀, HS, VUMPS(; verbosity=0, finalize=(iter, ψ, H, envs) -> changebonds(ψ, H, VUMPSSvdCut(; trscheme=truncerror(atol=1e-8)), envs), tol=1e-6))
        ES, _ = excitations(HS, QuasiparticleAnsatz(), 0, ψ; num=1)

        @test ES[1] ≈ EL[1]
    end
end

# Reference for `qp_matrix_element`: the double sum over B positions α (bra) and β (ket),
# evaluated term by term on the box α, β ∈ [1-N, W+N], with no resummation and no use of
# the gauge-condition pruning.  Each term is a finite contraction closed by the identity
# on both sides.  Terms whose leftmost excitation sits in one layer only, left of the
# window, are not contracted through the operator; instead the norm of the environment
# just past that site is returned as `lone`, which the gauge condition says is zero.
function truncated_qp_matrix_element(ϕ_bra, ϕ_ket, O, N; v0)
    M = MPSKitLEMPO
    c = M.QPMEContext(ϕ_ket)
    W = length(O)
    pp, p = ϕ_bra.momentum, ϕ_ket.momentum
    tot = zero(ComplexF64)
    lone = 0.0
    for α in (1 - N):(W + N), β in (1 - N):(W + N)
        bf = M._brabase(c, ϕ_bra, α)
        kf = M._ketbase(c, ϕ_ket, β)
        lo, hi = min(α, β, 1), max(α, β, W)
        E = id(ComplexF64, space(M._AL(c, lo), 1))
        pending = false
        for n in lo:0
            E = M._tsite(E, kf(n), bf(n), pending)
            pending = M._flip_pending(pending, kf(n), bf(n))
        end
        if pending
            lone = max(lone, norm(E))
            continue
        end
        E = M._window_env(O, c, bf, kf; E0=E)
        for n in 1:W
            pending = M._flip_pending(pending, kf(n), bf(n))
        end
        for n in (W + 1):hi
            E = M._tsite(E, kf(n), bf(n), pending)
            pending = M._flip_pending(pending, kf(n), bf(n))
        end
        t = M._tr2(E)
        α == β && (t -= v0 * M._ovl(c, ϕ_bra, ϕ_ket, α))
        tot += cis(-pp * α + p * β) * t
    end
    return tot, lone
end

# The EMT form factor ⟨ϕ(p')|O_0|ϕ(p)⟩ of the ℤ₂ gauge theory, with O_0 the cell-0
# energy density.  Only the MODULUS of the off-diagonal element is pinned: a QP
# eigenvector carries an arbitrary global phase, so the phase of the matrix element
# varies from one VUMPS run to the next while |F| does not.
@testset "QP matrix element: ℤ₂ gauge theory EMT form factor" begin
    g, J, h = 1.0, 1.0, 1.0
    H = infinite_z2_gauge(2; g, J, h)
    O = z2_gauge_emt(; g, J, h)
    @test length(O) == 3

    ψ₀ = InfiniteMPS(physicalspace(H), fill(ℤ₂Space(0 => 8, 1 => 8), length(H)))
    ψ, = find_groundstate(ψ₀, H, VUMPS(; verbosity=0, tol=1e-12, maxiter=500))
    _, qp0 = excitations(H, QuasiparticleAnsatz(), 0.0, ψ; num=1)
    _, qpq = excitations(H, QuasiparticleAnsatz(), 0.7, ψ; num=1)
    ϕ_ket, ϕ_bra = qp0[1], qpq[1]

    # ⟨vac|O_0|vac⟩ is the ground-state energy per unit cell, and is the connected
    # subtraction `qp_matrix_element` applies by default.  Σ_cells O_0 = H, so it must
    # agree with the LEMPO's own expectation value.
    v0 = MPSKitLEMPO._vacuum_expectation(O, MPSKitLEMPO.QPMEContext(ϕ_ket))
    @test abs(imag(v0)) < 1e-10
    @test real(v0) ≈ real(expectation_value(ψ, H)) rtol = 1e-8

    # Zero momentum transfer.  Σ_cells O_0 = H forces M(p,p)/⟨ϕ|ϕ⟩ = E(p), so the
    # normalized form factor is exactly 1.  This cross-checks `qp_matrix_element`
    # against `expectation_gap`, which reaches the same physics by a wholly independent
    # route (the quasiparticle environments of `qp_env.jl`).
    E0 = real(expectation_gap(ϕ_ket, H))
    F_diag = qp_matrix_element(ϕ_ket, ϕ_ket, O; normalize=true)
    @test abs(imag(F_diag)) < 1e-8
    @test abs(F_diag) / E0 ≈ 1 rtol = 1e-8

    # Nonzero momentum transfer: modulus only, the phase is arbitrary.  Two independent
    # converged runs agreed on this to ~8e-12, so 1e-6 is a loose pin, not a fudge.
    F_offdiag = qp_matrix_element(ϕ_bra, ϕ_ket, O; normalize=true)
    @test abs(F_offdiag) ≈ 4.5922713417 rtol = 1e-6

    # Against the truncated double sum, which needs neither the pruning nor the
    # resummation.  The truncation error falls off exponentially in N (≈1e-4 at N = 6,
    # ≈1e-10 at N = 12) and plateaus at ≈1e-11 from N = 18, set by the linear-solver
    # tolerance of the tails; 1e-9 sits well above that floor.  The pair (p' = 0.7,
    # p = 0) exercises the regularized singular solve of a mixed transfer matrix, and
    # the forward pair that of T_LL and T_RR.
    for (ϕb, ϕk) in ((ϕ_bra, ϕ_ket), (ϕ_ket, ϕ_ket))
        exact = qp_matrix_element(ϕb, ϕk, O)
        trunc, lone = truncated_qp_matrix_element(ϕb, ϕk, O, 18; v0)
        @test lone < 1e-12
        @test abs(trunc - exact) / abs(exact) < 1e-9
    end

    # link_fcts[end] has no bond left to act on: the operator bond closes at the edge
    bad = FiniteLEMPOHamiltonian(O.mpo, Union{Missing,Function}[O.link_fcts[1:2]..., c -> 1.0])
    @test_throws ArgumentError qp_matrix_element(ϕ_bra, ϕ_ket, bad)
end

end
