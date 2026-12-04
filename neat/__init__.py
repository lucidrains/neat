# single source of truth for the version - bump with `just bump <version>`
__version__ = "0.0.18"

from neat.neat import (
    NEAT,
    Topology,
    Network,
    behavior_clone,
    TaskRouter,
    set_seed,
    get_population_connection_costs,
    get_population_modularity_q
)

from neat.baldwin import BaldwinNEAT, PredictiveCodingMemory

