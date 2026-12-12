using Documenter
using MPSKitLEMPO, MPSKit

makedocs(
    sitename = "MPSKitLEMPO.jl",
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://benjamints.github.io/MPSKitLEMPO.jl/stable/",
        assets = String[],
    ),
    modules = [MPSKitLEMPO],
    pages = [
        "Home" => "index.md",
        "User Guide" => [
            "Getting Started" => "guide/getting_started.md",
            "Finite LEMPO" => "guide/finite_lempo.md",
            "Infinite LEMPO" => "guide/infinite_lempo.md",
            "Quasiparticles" => "guide/quasiparticles.md",
            "Fermions" => "guide/fermions.md",
        ],
        "API Reference" => "api/reference.md"
    ],
    checkdocs = :exports,
    # DOCS_DRAFT=true skips running the examples (quick local check of text and references)
    draft = get(ENV, "DOCS_DRAFT", "false") == "true",
)

deploydocs(
    repo = "github.com/benjamints/MPSKitLEMPO.jl.git",
    devbranch = "main",
)
