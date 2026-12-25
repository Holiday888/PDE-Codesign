"""Three Gymnasium tasks for joint design and control."""

from .reaction_diffusion import ReactionDiffusion
from .reaction_diffusion_3d import ReactionDiffusion3D
from .transport import Transport

ENVIRONMENTS = {
    "reaction_diffusion": ReactionDiffusion,
    "transport": Transport,
    "reaction_diffusion_3d": ReactionDiffusion3D,
}


def make(name, *, steps=30):
    """Create an environment with an explicit control horizon."""
    if name not in ENVIRONMENTS:
        raise ValueError(f"Choose one of {', '.join(ENVIRONMENTS)}.")
    return ENVIRONMENTS[name](steps=steps)
