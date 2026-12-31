"""Sampler options superseded by the recipe's (``base/gen_base.py``), kept so older configs and
checkpoints still run unchanged:

```
scale_dist   ``trunc_norm`` (the default of a config without the key), ``uniform``, ``logit_norm``
base_dist    ``iso`` (isotropic momentum and position directions), ``iso_pos`` (isotropic positions only)
tanh_theta   off: a wrapped-normal polar angle; on without a shape exponent (configs without ``ang_shape``)
bs_frac      > 0: a share of the events has its exit positions sampled about the antipode
iso          the fully isotropic start of inverse-mask events (``mask_conf.p_forward < 1``);
             ``BaseDist.gen_base_wrapper`` hands a batch that holds any to ``x0_inverse_mask``
```

``GenerateBase`` derives from ``LegacySampler``: its ``__call__`` hands every batch whose options are not the recipe's
to the ``__call__`` here, and ``rd_scale`` / ``poles`` / ``iso_dirs`` / ``iso`` stay reachable on it (``lego_eval``
tests for ``iso_dirs``). The methods read the parameters ``GenerateBase`` holds (``kappa``, ``ang_pow``,
``sm_scale``, ``sm_pow``).
"""

import torch
import torch.nn.functional as F

from legofmt import rng as R
from legofmt.base.base_dists import Angles, Energy
from legofmt.data.struct import _F
from legofmt.geometry.geom_trafos import GeomTrafos

_GEOM = GeomTrafos()


def sample_dirs(
    n: tuple, loc_cc, kappa: torch.Tensor,
    bs_frac: float = 0.0, tanh_theta: bool = False, ang_pow=None,
    rng=None, elem=None, stream: int = 0,
):
    """Samples unit directions about ``loc_cc``: ``sample_directions`` (``base/gen_base.py``) with the legacy options.

    ```
    theta = |wrap(2 z / kappa)|               the polar angle to ``loc_cc``: a wrapped normal
    theta = pi |tanh(z / kappa)|              ``tanh_theta``
    theta = pi |tanh(z / kappa)| ** ang_pow   ``tanh_theta`` with ``ang_pow`` (``Angles``): kappa sets the scale,
                                              ``ang_pow`` the shape
    ```

    ``z ~ N(0, 1)``; the azimuth is uniform.

    Used for starting old flows near the incoming particle's direction and exit point (``LegacySampler.poles``).

    Args:
        n:          the shape of the result without its last axis, (B, n_out).
        loc_cc:     (B, 1, 3), each event's axis.
        kappa:      the concentration, broadcast against ``n``.
        bs_frac:    the first ``round(bs_frac * B)`` events are sampled about the antipode of their axis, with all
            their slots.
        tanh_theta: the tanh form of ``theta`` in place of the wrapped normal.
        ang_pow:    the exponent of the tanh form; None: no exponent.
        rng:        keyed noise (``legofmt.rng.EventRNG``): ``theta`` reads ``stream``, the azimuth ``stream + 1``,
            at the element ids ``elem`` (shape ``n``). None: torch's noise.

    Returns:
        Unit vectors ``(*n, 3)``.
    """
    normal = lambda: torch.randn(n, device=loc_cc.device) if rng is None else rng.normal(stream, elem).to(loc_cc)
    loc = _GEOM.to_sph(loc_cc).expand((*n, -1))
    if bs_frac > 0.0:
        loc = loc.clone()
        loc[:round(bs_frac * n[0]), ..., 0] += torch.pi
    loc_theta, loc_phi = loc.split(1, -1)
    if tanh_theta and ang_pow is not None:
        samples_theta = torch.pi * Angles(kappa, ang_pow).sample(normal())
    elif tanh_theta:   # no shape exponent (configs without ang_shape)
        samples_theta = torch.pi * (normal() / kappa).tanh().abs()
    else:
        z = 2 / kappa * normal()
        samples_theta = ((z + torch.pi) % (2 * torch.pi) - torch.pi).abs()   # wrapped normal
    samples_phi = 2 * torch.pi * (torch.rand_like(samples_theta) if rng is None
                                  else rng.uniform(stream + 1, elem).to(samples_theta))
    sph = torch.stack((samples_theta, samples_phi), dim=-1)
    return _GEOM.to_cc(_GEOM.rotate(sph, loc_theta, loc_phi + torch.pi / 2))


def sample_iso(n: tuple, device=None, rng=None, elem=None, stream: int = 0):
    """Samples isotropic unit directions, ``(*n, 3)``.

    Keyed (``rng``, ``elem`` as in ``sample_dirs``), the azimuth reads ``stream`` and the polar angle ``stream + 1``.

    Used for starting old flows in directions that do not depend on the incoming particle (``LegacySampler``).
    """
    rand  = lambda s: torch.rand(n, device=device) if rng is None else rng.uniform(stream + s, elem).float().to(device)
    phi   = 2 * torch.pi * rand(0)
    theta = torch.acos(2 * rand(1) - 1)
    return _GEOM.to_cc(torch.stack((theta, phi), dim=-1))


def x0_inverse_mask(model, ds_t, rng):
    """Samples ``x_0`` for a batch with inverse-mask events, which generate the incoming particle from the outgoing set.

    An inverse-mask event starts from the isotropic sample (``LegacySampler.iso``), which is sampled first; a forward
    event starts from the head's prior, as in ``BaseDist.gen_base_wrapper``.

    Used for starting flows that infer the incoming particle from the outgoing ones (``BaseDist.gen_base_wrapper``).

    Args:
        model: the ``Flow``.
        ds_t:  the batch (``DataStruct``).
        rng:   as in ``gen_base_wrapper``.

    Returns:
        ``x_0`` (B, N, 7).
    """
    data, m, fwd = ds_t.f.model_in, ds_t.m.full, ds_t.m.is_forward
    x0 = model.gen_base.iso(m.shape, data.device, rng=rng)
    x0 = torch.where(fwd.view(-1, 1, 1), model._sample_prior(ds_t, rng), x0)   # it also sets the batch's prior
    return torch.where((m == 1).unsqueeze(-1), x0, data)


class LegacySampler:
    """The sampler's options, and the sampling for every option but the recipe's."""

    def __init__(self, base_conf: dict):
        self.base_dist = base_conf.get("base_dist", "poles")
        self.tanh_theta = base_conf.get("tanh_theta", False)
        self.bs_frac = base_conf.get("bs_frac", 0.0)
        self.scale_dist = base_conf.get("scale_dist", "trunc_norm")

        if self.base_dist not in ("poles", "iso", "iso_pos"):
            raise ValueError(f"base_dist must be 'poles', 'iso', or 'iso_pos', got {self.base_dist!r}")

    def is_recipe(self) -> bool:
        """Returns whether the options are the recipe's: the sampling ``GenerateBase.__call__`` spells out.

        Part of ``GenerateBase.__call__``, which leaves any other options to ``LegacySampler.__call__``.
        """
        return (self.scale_dist == "sm_norm" and self.base_dist == "poles" and bool(self.tanh_theta)
                and self.bs_frac == 0 and self.ang_pow is not None)

    def __call__(self, ds_t, rng=None):
        """Samples ``x_0`` for a batch with any option but the recipe's.

        Joins the data's prefix tokens and incoming token with a sample per outgoing slot (``poles`` / ``iso_dirs``),
        then writes ``z ~ N(0, 1)`` on the E_dep token. Arguments and result as in ``GenerateBase.__call__``.

        Used for starting old flows from the prior that they were trained with (``GenerateBase.__call__``).
        """
        f, shape = ds_t.f, ds_t.f.out_pid.shape
        elem = None if rng is None else R.species_rank_ids(f.out_pid.long())
        if self.base_dist == "iso":
            tokens = self.iso_dirs(shape, incoming_rt=f.in_cc, rng=rng, elem=elem)
        else:
            tokens = self.poles(shape, incoming_rt=f.in_cc, iso_pos=(self.base_dist == "iso_pos"), rng=rng, elem=elem)
        x0 = torch.cat((f.non_cc, tokens), dim=1)
        _F(x0).edep[:] = R.Noise(x0.shape[:1], x0.device, rng).normal(R.EDEP)
        return x0

    def rd_scale(self, shape, e_in, rng=None, elem=None):
        """Samples the outgoing slots' energy channel ``e_in * u`` as ``scale_dist`` says.

        ```
        trunc_norm   u = 1 + z,   z ~ N(0, 1) truncated to [-1, 0]
        uniform      u ~ U(0, 1)
        sm_norm      u = Energy(sm_scale, sm_pow).sample(z)
        logit_norm   u = sigmoid(z)
        ```

        Shared by ``poles`` and ``iso_dirs``.

        Args:
            shape: (B, n_out).
            e_in:  one factor per event, B values.
            rng:   keyed noise (``legofmt.rng.EventRNG``) at the element ids ``elem``; None: torch's noise.

        Returns:
            (B, n_out, 1).

        Raises:
            ValueError: an unknown ``scale_dist``.
        """
        u = None if rng is None else rng.uniform(R.BASE_E, elem)[..., None]   # float64 until the end
        normal = lambda: torch.randn((*shape, 1), device=e_in.device) if u is None else torch.special.ndtri(u)
        if self.scale_dist == "trunc_norm":
            if u is None:
                u = torch.nn.init.trunc_normal_(e_in.new_empty((*shape, 1)), std=1.0, a=-1.0, b=0.0) + 1.0
            else:  # N(0, 1) truncated to [-1, 0] by its inverse CDF
                lo = torch.special.ndtr(torch.tensor(-1.0, dtype=u.dtype))
                u = torch.special.ndtri(lo + u * (0.5 - lo)) + 1.0
        elif self.scale_dist == "uniform":
            u = torch.rand((*shape, 1), device=e_in.device) if u is None else u
        elif self.scale_dist == "sm_norm":
            u = Energy(self.sm_scale, self.sm_pow).sample(normal()[..., 0])[..., None]   # parameters: per slot
        elif self.scale_dist == "logit_norm":
            u = torch.sigmoid(normal())  # smooth, symmetric on (0,1)
        else:
            raise ValueError("Unknown scale_dist")
        return e_in.view(-1, 1, 1) * u.to(e_in)

    def poles(self, shape, incoming_rt, iso_pos=False, rng=None, elem=None):
        """Samples the outgoing slots about the incoming particle (``base_dist: poles`` / ``iso_pos``).

        The energy channel is ``rd_scale``'s; the momentum directions concentrate around the incoming momentum, the
        position directions around the incoming position (``iso_pos``: isotropic). ``bs_frac`` acts on the positions.

        ``shape`` is (B, n_out), ``incoming_rt`` the incoming token (B, 1, 7); ``rng`` and ``elem`` as in
        ``sample_dirs``. Returns (B, 1 + n_out, 7): the incoming token, then the samples.

        Part of ``__call__``.
        """
        p_cc = F.normalize(incoming_rt[..., 1:4], dim=-1)
        loc_cc = incoming_rt[..., -3:]
        e_sc = self.rd_scale(shape, torch.ones_like(incoming_rt[..., 0:1]), rng=rng, elem=elem)
        if iso_pos:
            x = sample_iso(shape, device=incoming_rt.device, rng=rng, elem=elem, stream=R.BASE_POS)
        else:
            x = sample_dirs(
                shape, loc_cc, self.kappa, self.bs_frac, self.tanh_theta, self.ang_pow,
                rng=rng, elem=elem, stream=R.BASE_POS)
        p_ = sample_dirs(shape, p_cc, self.kappa, 0.0, self.tanh_theta, self.ang_pow,
                         rng=rng, elem=elem, stream=R.BASE_MOM)
        base = torch.cat((e_sc, p_, x), dim=-1)
        return torch.cat((incoming_rt, base), dim=1)

    def iso_dirs(self, shape, incoming_rt, rng=None, elem=None):
        """Samples the outgoing slots with isotropic momentum and position directions (``base_dist: iso``).

        The energy channel is ``rd_scale``'s. Arguments and result as in ``poles``.

        Part of ``__call__``; ``lego_eval`` tests for it by name.
        """
        e_sc = self.rd_scale(shape, torch.ones_like(incoming_rt[..., 0:1]), rng=rng, elem=elem)
        p_ = sample_iso(shape, device=incoming_rt.device, rng=rng, elem=elem, stream=R.BASE_MOM)
        x  = sample_iso(shape, device=incoming_rt.device, rng=rng, elem=elem, stream=R.BASE_POS)
        base = torch.cat((e_sc, p_, x), dim=-1)
        return torch.cat((incoming_rt, base), dim=1)

    @torch.no_grad()
    def iso(self, shape, device, rng=None):
        """Samples the start of inverse-mask events on every token, (*shape, 7).

        The energy channel is uniform on (0, 1), the momentum and position directions are isotropic. Not
        ``base_dist: iso``, which is ``iso_dirs``.

        Used for generating the incoming particle, which the usual prior would need to know (``x0_inverse_mask``).
        """
        elem = None if rng is None else torch.arange(shape[1], device=device).expand(shape)
        e = (torch.rand((*shape, 1), device=device) if rng is None
             else rng.uniform(R.ISO_E, elem)[..., None].float().to(device))
        p = sample_iso(shape, device=device, rng=rng, elem=elem, stream=R.ISO_MOM)
        x = sample_iso(shape, device=device, rng=rng, elem=elem, stream=R.ISO_POS)
        return torch.cat((e, p, x), dim=-1)
