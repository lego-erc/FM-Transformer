"""The autoencoder of the E_dep layers (``model_conf.edep_ae``): K latents per event, decoded by sampling each layer.

```
encode    z = (enc(log(E + LOG_OFFSET)) - z_mu) / z_sd                E: the deposits per layer [MeV], z: K latents

decode    a_l, (log w, mu, log sig)_lm = dec([z z_sd + z_mu, log tot])    tot: the event's total deposit [MeV];
                                                                          per layer l and mixture component m
          P(E_l = 0)             = sigmoid(a_l)
          p(log E_l | E_l > 0)   = sum_m w_lm N(log E_l; mu_lm, sig_lm)
```

The flow generates the K standardised latents as one extra token of the network (``model_args.lat_dim``). After the
solve, ``sample`` samples every layer from its own zero-deposit probability and log-E Gaussian mixture, given the
latents and the event's total, and rescales the layers to that total. A decoder that returned one value per layer would
give thin layers too small a mean and spread, whatever K: the latents leave out each layer's own noise, which is
uncorrelated across layers. Each sampled deposit is clamped at the layer's largest deposit in the training data, because
a single far-tail value would take most of the total in the rescaling. When every layer is sampled empty, the total goes
to the layer least likely to be empty. All energies are in MeV.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from legofmt.base.base_dists import LOG_SQRT_2PI
from legofmt.rng import AE_MIX, AE_NORM, AE_ZERO, categorical, normal_like, uniform_like

LOG_OFFSET = 0.1   # [MeV], in the encoder's log(E + LOG_OFFSET): about a MIP's deposit in 0.3 mm Si


class EdepLayerAE(nn.Module):
    """The autoencoder: an MLP encoder to K latents, and an MLP decoder to each layer's zero-deposit logit and mixture.

    Both MLPs have the width ``hidden``; each layer's mixture has ``n_mix`` components.
    """

    def __init__(self, n_layers: int, K: int, hidden: int = 512, n_mix: int = 8) -> None:
        super().__init__()
        self.n_layers, self.K, self.n_mix = n_layers, K, n_mix
        self.enc = _mlp(n_layers, K, hidden, 2)
        self.dec = _mlp(K + 1, n_layers * (1 + 3 * n_mix), hidden, 3)
        # set after training (``scripts/train_edep_ae.py``): the latents' mean and std, and each layer's largest log
        # deposit in the training data
        self.register_buffer("z_mu", torch.zeros(K))
        self.register_buffer("z_sd", torch.ones(K))
        self.register_buffer("log_e_max", torch.full((n_layers,), float("inf")))

    def encode(self, E: Tensor) -> Tensor:
        """Encodes per-layer deposits (B, n_layers) [MeV] into standardised latents (B, K).

        Used for letting the flow generate the deposits of many layers as a few numbers
        (e.g. ``TrainStep._latent_ends``).
        """
        return (self.enc(torch.log(E + LOG_OFFSET)) - self.z_mu) / self.z_sd

    def _decode(self, z: Tensor, tot: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Decodes standardised latents (B, K) and totals (B, 1) [MeV] into each layer's ``(a, log w, mu, log sig)``.

        ``a`` is (B, n_layers), the zero-deposit logit. The mixture's parameters are (B, n_layers, n_mix): ``log w``
        normalised, ``log sig`` clamped to [-7, 3].

        Shared by ``nll`` and ``sample``.
        """
        M = self.n_mix
        h = self.dec(torch.cat((z * self.z_sd + self.z_mu, torch.log(tot)), dim=-1))
        per_layer = h.unflatten(-1, (self.n_layers, 1 + 3 * M))
        a, log_w, mu, log_sig = per_layer.split((1, M, M, M), dim=-1)
        return a.squeeze(-1), torch.log_softmax(log_w, dim=-1), mu, log_sig.clamp(-7, 3)

    def nll(self, E: Tensor) -> Tensor:
        """Returns the mean negative log-likelihood, over events and layers, of the deposits ``E`` (B, n_layers) [MeV].

        ```
        log p(E_l) = log sigmoid(a_l)                                              E_l = 0
                   = log sigmoid(-a_l) + log sum_m w_lm N(log E_l; mu_lm, sig_lm) - log E_l    E_l > 0
        ```

        ``- log E_l`` makes it the density of E, not of log E. Every event must have a deposit: the decoder takes the
        log of the event's total.

        Used for training the autoencoder that generates the deposits per layer (``scripts/train_edep_ae.py``).
        """
        a, log_w, mu, log_sig = self._decode(self.encode(E), E.sum(-1, keepdim=True))
        log_e = torch.log(E.clamp(min=1e-12)).unsqueeze(-1)
        log_n = -0.5 * ((log_e - mu) / torch.exp(log_sig)) ** 2 - log_sig - LOG_SQRT_2PI
        log_p = torch.logsumexp(log_w + log_n, dim=-1) - log_e.squeeze(-1)
        log_empty, log_filled = F.logsigmoid(a), F.logsigmoid(-a)
        return -torch.where(E <= 0, log_empty, log_filled + log_p).mean()

    @torch.no_grad()
    def sample(self, z: Tensor, tot: Tensor, rng=None) -> Tensor:
        """Samples per-layer deposits that sum to each event's total.

        ```
        m     ~ Categorical(w_l)                         a mixture component per layer l
        log_e = mu_lm + sig_lm n,   n ~ N(0, 1)
        E_l   = 0 with probability sigmoid(a_l),   else exp(min(log_e, log_e_max_l))
        E     = E tot / sum_l E_l                        all zero: the total goes to the layer with the smallest a_l
        ```

        Used for generating how the deposit is spread over the layers of a target (``Flow.sample_edep_layers``).

        Args:
            z:   (B, K), the standardised latents.
            tot: (B,) or (B, 1), the events' total deposits [MeV]; an event with ``tot <= 0`` gets zeros.
            rng: keys the noise on the event and the layer (``legofmt.rng.EventRNG``); None: torch's noise.

        Returns:
            (B, n_layers), the deposits [MeV].
        """
        z, tot  = z.float(), tot.float().reshape(-1, 1)
        a, log_w, mu, log_sig = self._decode(z, tot.clamp(min=1e-6))
        m, n, u  = _layer_noise(a, log_w, rng)
        log_e    = _pick(mu, m) + torch.exp(_pick(log_sig, m)) * n
        is_empty = u < torch.sigmoid(a)
        E        = torch.where(is_empty, 0.0, torch.exp(torch.minimum(log_e, self.log_e_max)))

        all_zero   = E.sum(-1, keepdim=True) == 0
        smallest_a = a.argmin(-1, keepdim=True)   # the layer least likely to be empty
        E          = torch.where(all_zero, E.scatter(-1, smallest_a, 1.0), E)
        return torch.where(tot > 0, E * tot / E.sum(-1, keepdim=True), 0.0)


def build_edep_ae(spec: dict) -> EdepLayerAE:
    """Constructs the per-layer E_dep autoencoder from ``spec``, frozen and in eval mode.

    Used for flows that also generate the deposit in each layer of a target (``Flow.__init__``).

    Args:
        spec: ``{"config", "state_dict"}``, the output of ``scripts/train_edep_ae.py``, which a flow checkpoint
            keeps in ``model_conf.edep_ae``.
    """
    ae = EdepLayerAE(**spec["config"])
    ae.load_state_dict(spec["state_dict"])
    ae.requires_grad_(False)
    return ae.eval()


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _mlp(n_in: int, n_out: int, hidden: int, depth: int) -> nn.Sequential:
    """Builds an MLP from ``n_in`` to ``n_out``: ``depth`` hidden layers of width ``hidden``, each with a GELU.

    Shared by the encoder and the decoder of ``EdepLayerAE``.
    """
    layers, width = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(width, hidden), nn.GELU()]
        width   = hidden
    return nn.Sequential(*layers, nn.Linear(hidden, n_out))


def _pick(p: Tensor, m: Tensor) -> Tensor:
    """Returns ``p`` (B, n_layers, n_mix) at each layer's mixture component ``m`` (B, n_layers, 1): (B, n_layers).

    Part of ``EdepLayerAE.sample``.
    """
    return p.gather(-1, m).squeeze(-1)


def _layer_noise(a: Tensor, log_w: Tensor, rng) -> tuple[Tensor, Tensor, Tensor]:
    """Samples per layer a mixture component (B, n_layers, 1), a standard normal and a uniform (B, n_layers).

    torch's noise, or with ``rng`` keyed on the event and the layer.

    Part of ``EdepLayerAE.sample``.
    """
    layer = torch.arange(a.shape[-1], device=a.device)
    m = categorical(torch.softmax(log_w, dim=-1), rng, AE_MIX, layer).unsqueeze(-1)
    n = normal_like(a, rng, AE_NORM, layer)
    u = uniform_like(a, rng, AE_ZERO, layer)
    return m, n, u
