function MPSKit.environments(
        below::WindowMPS, O::InfiniteLEMPOHamiltonian, above = below;
        lenvs = MPSKit.environments(below.left_gs, O, below.left_gs),
        renvs = MPSKit.environments(below.right_gs, O, below.right_gs)
    )
    leftstart = copy(lenvs.GLs[1])
    rightstart = copy(renvs.GRs[end])

    return initialize_environments(below, O, above, leftstart, rightstart)
end