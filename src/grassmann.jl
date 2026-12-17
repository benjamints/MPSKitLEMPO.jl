function GrassmannMPS.fg(
        state::InfiniteMPS, operator::Union{O, LazySum{O}},
        envs::AbstractMPSEnvironments = environments(state, operator, state);
        timeroutput = nothing, backend = MPSKit.DefaultBackend(), scheduler = Defaults.scheduler[]
    ) where {O <: InfiniteLEMPOHamiltonian}
    recalculate!(envs, state, operator, state; timeroutput, backend, scheduler)
    f = expectation_value(state, operator, envs)
    isapprox(imag(f), 0; atol = eps(abs(f))^(3 / 4)) || @warn "MPO might not be Hermitian: $f"

    A = Core.Compiler.return_type(Grassmann.project, Tuple{eltype(state), eltype(state)})
    gs = Vector{A}(undef, length(state))
    allocator = MPSKit.default_allocator(state, scheduler)
    tmap!(gs, 1:length(state); scheduler) do i
        AC′ = MPSKit.AC_projection(i, state, operator, state, envs; backend, allocator)
        g = Grassmann.project(AC′, state.AL[i])
        return rmul(g, state.C[i]')
    end
    return real(f), gs
end