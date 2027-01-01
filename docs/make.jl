using Documenter, DynamicsKit
using Plots: Plots, mm

Plots.default(size=(700, 420), dpi=120, left_margin=4mm)

makedocs(;
    sitename="DynamicsKit.jl",
    modules=[DynamicsKit],
    repo=Remotes.GitHub("victor-ci", "DynamicsKit.jl"),
    format=Documenter.HTML(;
        canonical="https://victor-ci.github.io/DynamicsKit.jl/stable/",
        edit_link="main",
        prettyurls=get(ENV, "CI", "false") == "true",
    ),
    checkdocs=:exports,
    pages=[
        "Home" => "index.md",
        "Start" => ["getting-started.md", "your-own-system.md", "reading-results.md"],
        "Methods" => [
            "sweeps.md", "lyapunov.md", "continuation.md", "atlas.md", "coexistence.md", "bifurcation-points.md",
            "nonsmooth.md",
        ],
        "Circuits in practice" => ["robust-chaos.md", "tolerances.md", "drift.md", "noise.md"],
        "More" => ["systems.md", "performance.md", "validation.md"],
        "Reference" => [
            "Systems and simulation" => "api/" .* ["systems.md", "sweeps.md", "lyapunov.md", "coexistence.md"],
            "Periodic orbits and bifurcations" => "api/" .* [
                "continuation.md", "atlas.md", "bifurcation-points.md", "nonsmooth.md", "connecting-orbits.md",
            ],
            "Robustness" => "api/" .* [
                "robust-chaos.md", "tolerances.md", "drift.md", "noise.md", "measurements.md",
            ],
            "Output and tools" => "api/" .* ["plots.md", "json.md", "building-blocks.md"],
        ],
    ],
)
