"""How a network is given a draw and a share so that a threshold near 0 is easy to learn (tiles.integer has the same in
integers), and the salt that keeps a model's own draws apart from its world's.
"""

import torch

# A draw u is read as u and log(u) / LOG_SCALE: a rare event fires when u falls under a small threshold (0.002, say), a cliff in
# the last fraction of u's range but an ordinary boundary in log u.
LOG_SCALE = 8.0
# A model draws its decisions from the hash its world's draws come from, under the world's seed with these bits flipped: they
# are as reproducible, and are not the draws it was given to read.
DECISION_SALT = 0x6C8E9CF5


def encode_noise(u: torch.Tensor) -> torch.Tensor:
    return torch.cat([u, torch.log(u.clamp_min(2.0**-24)) / LOG_SCALE], -1)


def fine(v: torch.Tensor) -> torch.Tensor:
    """A value in [0, 1] at three resolutions (v, 16 v and 256 v, clipped): a threshold near 0 (a plant's last health,
    an animal's last energy) becomes an ordinary boundary, as log(u) does for draws. On the chip: a shift and a saturate."""
    return torch.stack([v, (16 * v).clamp(0, 1), (256 * v).clamp(0, 1)], -1)
