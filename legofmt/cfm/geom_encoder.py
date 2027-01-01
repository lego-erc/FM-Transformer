"""K summary tokens of a layered stack, in the network's width ``h_dim`` (``model_args.geom_encoder``).

```
layer      [t mm, rho g/cm3, Z, A], beam side first

features   log t, log rho, Z / 100, log A, log t_x0, log t_lam, log(rho t)      the material; t_x0 = t / X0 and
                                                                                t_lam = t / lambda_I
           sin, cos of 2 pi depth_x0 / p and of 2 pi depth_lam / (p / 10)       the depth of the layer's centre
           depth_x0 / 30, depth_lam / 3

encoder    h      = Encoder([summary_1 .. summary_K | inp(features)])
           tokens = out(h_1 .. h_K)
```

``depth_x0`` is in radiation lengths and ``depth_lam`` in interaction lengths, both summed from the beam side: physical
depth rather than the layer index, so stacks of different layer counts line up. ``p`` are ``N_FREQ`` log-spaced periods
from 0.2 to 60 radiation lengths. The summary tokens are learned, the encoder is a small bidirectional x-transformers
``Encoder``, and ``out`` starts at zero, so an untrained encoder returns zero tokens.

The stack is fixed per model (it comes from the config), so the layer features are a non-persistent buffer and the
encoder runs once per call of the network, on a batch of one.
"""

import torch
from torch import Tensor, nn
from x_transformers import Encoder

from legofmt.geometry.material import interaction_length_mm, radiation_length_mm

N_FREQ = 8


def layer_features(layers: Tensor) -> Tensor:
    """Builds the encoder's features (Lg, 7 + 4 * N_FREQ + 2) from the layers (Lg, 4) = [t, rho, Z, A].

    Used for telling the network how much material a particle has crossed at each layer (``GeomEncoder.__init__``).
    """
    t, rho, Z, A = layers.unbind(-1)
    t_x0      = t / radiation_length_mm(rho, Z, A)
    t_lam     = t / interaction_length_mm(rho, A)
    depth_x0  = t_x0.cumsum(0) - t_x0 / 2                         # down to the layer's centre
    depth_lam = t_lam.cumsum(0) - t_lam / 2
    p         = _periods(layers.dtype)
    phase_x0  = 2 * torch.pi * depth_x0.unsqueeze(1) / p          # (Lg, N_FREQ)
    phase_lam = 2 * torch.pi * depth_lam.unsqueeze(1) / (p / 10)
    return torch.column_stack((
        torch.log(t), torch.log(rho), Z / 100, torch.log(A), torch.log(t_x0), torch.log(t_lam), torch.log(rho * t),
        torch.sin(phase_x0), torch.cos(phase_x0), torch.sin(phase_lam), torch.cos(phase_lam),
        depth_x0 / 30, depth_lam / 3,
    ))


class GeomEncoder(nn.Module):
    """The encoder of a layered stack into ``tokens`` summary tokens of width ``h_dim``.

    ``layers`` is (Lg, 4): each layer's ``[t mm, rho g/cm3, Z, A]``, beam side first. ``dim``, ``depth`` and ``heads``
    are the encoder's width, blocks and attention heads. With ``hide_scalars`` the tokens stand in for the
    conditioning scalar tokens, which the network then masks out of its attention.
    """

    def __init__(self, layers, h_dim: int, *, tokens: int = 4, dim: int = 128, depth: int = 3, heads: int = 4,
                 hide_scalars: bool = True) -> None:
        super().__init__()
        self.hide_scalars = hide_scalars
        feats = layer_features(torch.as_tensor(layers, dtype=torch.float64)).float()
        self.register_buffer("feats", feats.unsqueeze(0), persistent=False)
        self.K = tokens
        self.inp = nn.Linear(feats.shape[-1], dim)
        self.summary = nn.Parameter(torch.randn(tokens, dim) * 0.02)
        self.enc = Encoder(dim=dim, depth=depth, heads=heads)
        self.out = nn.Linear(dim, h_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self) -> Tensor:
        """Encodes the stack into its K summary tokens (1, K, h_dim).

        Used for conditioning the flow on several layers, not on one material (``CFMTrafo_x.forward``).
        """
        h = torch.cat((self.summary.unsqueeze(0), self.inp(self.feats)), dim=1)
        return self.out(self.enc(h)[:, :self.K])


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _periods(dtype) -> Tensor:
    """Returns the ``N_FREQ`` periods of the depth features, log-spaced from 0.2 to 60. Part of ``layer_features``."""
    shortest, longest = torch.log10(torch.tensor([0.2, 60.0], dtype=torch.float64)).tolist()
    return torch.logspace(shortest, longest, N_FREQ, dtype=dtype)
