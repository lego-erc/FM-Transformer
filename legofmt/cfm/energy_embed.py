"""Each outgoing token's energy in MeV, embedded for the network (``model_args.energy_feats``).

```
ln(E / cutoff) = (1 - e) ln(cap / cutoff)    e: the token's energy channel, cap: its scale's (``data/scales.py``)
z    = ln(E / cutoff) / log_range            about [0, 1]
h_E  = P [z, sin(f z), cos(f z)]             f = 2 pi (1 .. f_max), n_freq log-spaced frequencies
```

A line, such as the 511 keV photons, sits at one E but at an E_in-dependent value of the energy channel, which the
network's linearly embedded inputs would have to resolve to ~1e-3. ``P`` starts at zero: a fresh branch leaves the
network as it is.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.data.scales import EnergyScales
from legofmt.data.struct import n_prefix
from legofmt.geometry.zoom import EnergyZoom


def ln_out_energy(e: Tensor, e_in: Tensor, log_range: Tensor, margin: Tensor) -> Tensor:
    """Returns ``ln(E / cutoff)`` of the outgoing energy channels ``e``: ``OutEnergyScale.inv`` in log form.

    ``exp(e_in log_range) + margin`` is the energy's cap in units of the cutoff, with the incoming scalar ``e_in`` and
    ``log_range = ln(max_energy / cutoff)``. ``e`` is not held in [0, 1]: a solver's step error can take it outside
    (``energy_border`` holds it inside for the network).

    Used for giving a line such as the 511 keV photons the same value in every event (``EnergyEmbed.log_energies``).
    """
    return (1 - e) * torch.log(torch.exp(e_in * log_range) + margin)


class EnergyEmbed(nn.Linear):
    """Embeds ``ln(E / cutoff)`` of the outgoing tokens, with its sinusoids, into ``h_dim`` (module docstring).

    The class is itself the projection ``P``, an ``nn.Linear``; ``set_scale`` gives it the flow's energy scale.

    Args:
        h_dim:   the network's width.
        npdgids: the number of species indices, 0 (padding) included.
        n_freq:  the number of frequencies.
        f_max:   the highest one, in units of 2 pi.
    """

    def __init__(self, h_dim: int, npdgids: int, n_freq: int = 16, f_max: float = 1024.0) -> None:
        super().__init__(1 + 2 * n_freq, h_dim)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
        freqs = 2 * torch.pi * f_max ** (torch.arange(n_freq) / (n_freq - 1))
        self.register_buffer("freqs", freqs, persistent=False)
        self.register_buffer("log_range", torch.ones(()))                # ln(max_energy / cutoff)
        self.register_buffer("margin", torch.zeros(npdgids, npdgids))    # margin(pid_in, pid_out) / cutoff, by index
        self.zoom     = None         # the zoom the generated energies carry (``cfm/frame.py``)
        self.incoming = n_prefix()   # the incoming token's position

    def set_scale(self, scales: EnergyScales, pdgids: Tensor, zoom: EnergyZoom | None) -> None:
        """Sets the energy scale to the flow's: ``log_range``, the margin of every pair of species, and the zoom.

        Used for letting the network see outgoing energies in MeV (``Flow._build_model``).

        Args:
            scales: the flow's energy scales.
            pdgids: its vocabulary; the species ``pdgids[i]`` has the index ``i + 1``, and index 0 keeps margin 0.
            zoom:   ``model_conf.energy_zoom``; None: off.
        """
        margin_mev  = scales.out_margin_mev(pdgids.unsqueeze(1), pdgids.unsqueeze(0))   # of every pair of species
        in_scale    = scales.pen                                                        # the incoming energy's
        self.margin[1:, 1:] = (margin_mev / in_scale.cutoff).float()
        self.log_range.fill_(in_scale.log_range)
        self.zoom = zoom

    def forward(self, x: Tensor, pdgids: Tensor, gen: Tensor) -> Tensor:
        """Embeds the tokens' energies: (B, L, h_dim), 0 on the prefix and the incoming token.

        Runs ``log_energies``, then ``embed``.

        Used for generating sharp energy lines such as the 511 keV photons (``CFMTrafo_x.forward``).
        """
        return self.embed(self.log_energies(x, pdgids, gen))

    def log_energies(self, x: Tensor, pdgids: Tensor, gen: Tensor) -> Tensor:
        """Returns each outgoing token's ``z = ln(E / cutoff) / log_range``, and a flag that marks the outgoing tokens.

        Shared by ``forward`` and ``CFMTrafo_x._packed``, which packs the tokens before ``embed``.

        Args:
            x:      (B, L, in_dim), the tokens.
            pdgids: (B, L, 1), their species indices.
            gen:    (B, L) bool, the generated tokens: their energy carries the ``zoom``, which is undone.

        Returns:
            (B, L, 2): ``z`` and 1 on an outgoing token, 0 and 0 on the others; a padding slot's ``z`` is any number.
        """
        e,   e_in   = x[..., 0],      x[:, self.incoming, :1]          # (B, L), (B, 1)
        pid, pid_in = pdgids[..., 0], pdgids[:, self.incoming]
        margin      = self.margin[pid_in.long(), pid.long()]
        is_outgoing = torch.arange(x.shape[1], device=x.device) > self.incoming
        if self.zoom is not None:
            e = torch.where(is_outgoing & gen, self.zoom.inv(e), e)
        z = torch.where(is_outgoing, ln_out_energy(e, e_in, self.log_range, margin) / self.log_range, 0.0)
        return torch.stack((z, is_outgoing.expand_as(z).to(z.dtype)), dim=-1)

    def embed(self, log_energies: Tensor) -> Tensor:
        """Embeds the ``log_energies`` (..., 2), ``(z, is_outgoing)``: ``P [z, sin(f z), cos(f z)]``, (..., h_dim).

        The embedding is 0 on a token that is not outgoing.

        Shared by ``forward`` and ``CFMTrafo_x._packed``.
        """
        z, is_outgoing = log_energies.split(1, dim=-1)
        phase = z * self.freqs
        feats = torch.cat((z, torch.sin(phase), torch.cos(phase)), dim=-1)
        h     = F.linear(feats.double(), self.weight.double(), self.bias.double())   # float64: free of TF32's noise
        return is_outgoing * h.to(z.dtype)
