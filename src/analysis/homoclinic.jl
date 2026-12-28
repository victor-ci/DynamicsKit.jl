# Homoclinic and heteroclinic connections of equilibria and saddle cycles, solved as boundary-value problems with
# projection conditions at both ends. The files use each other's types, so their order matters.

include("homoclinic/projection.jl")
include("homoclinic/corrector.jl")
include("homoclinic/saddle_cycle.jl")
include("homoclinic/continuation.jl")
include("homoclinic/api.jl")
