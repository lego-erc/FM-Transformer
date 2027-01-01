"""Options of the network superseded by the recipe (``cfm/cfm_trafo_x.py``), kept so older configs and
checkpoints still run unchanged:

```
time_cond: false   no time: one learned condition for every token (``global_cond``); the one-step models of
                   ``legacy/direct.py`` are built this way
per-token t / d    times of shape (B, L) in place of one per event (B, 1)
dim_in_out         a projection into and out of the encoder (it has to equal ``h_dim``)
grad_ckpt          gradient checkpointing of every encoder block
```

The functions take the network, a ``CFMTrafo_x``, as ``field``: its ``__init__`` ends with ``init_options``, and its
``forward`` hands a call to ``legacy_forward`` when the network has ``time_cond: false`` or ``dim_in_out``, or the
call's times come per token (``needs_legacy``). ``grad_ckpt`` only wraps the encoder blocks.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from legofmt.cfm.event_cond import per_event_condition


def pin_per_token(t: Tensor, d: Tensor | None, mask: Tensor, attn_mask: Tensor) -> tuple[Tensor, Tensor | None]:
    """Pins per-token times on the conditioning tokens: ``t = 1`` and ``d = 0`` (they are not transported).

    Returns ``(t, d)``, each (B, L); a None ``d`` stays None.

    Used for telling the network which tokens are given when each token has its own time (``ProjectModel._times``).
    """
    t = torch.where(mask == 1, t.expand_as(attn_mask), 1.0)
    if d is not None:
        d = torch.where(mask == 1, d.expand_as(attn_mask), 0.0)
    return t, d


def init_options(field, time_cond: bool, dim_in_out: int | None, grad_ckpt: bool) -> None:
    """Applies the options to ``field``, which ``CFMTrafo_x.__init__`` has built.

    The last step of ``CFMTrafo_x.__init__``, for the legacy options.

    Raises:
        ValueError: ``step_cond`` with ``time_cond: false``.
    """
    field.time_cond    = time_cond
    field._legacy_opts = not time_cond or dim_in_out is not None
    if grad_ckpt:
        for _norms, _block, _residual in field.vf.attn_layers.layers:
            _block.forward = partial(checkpoint, _block.forward, use_reentrant=False)
    if not time_cond:
        if field.step_cond:
            raise ValueError("step_cond=True requires time_cond=True")
        del field.freqs, field.mask_freqs
        field.global_cond = nn.Parameter(torch.zeros(1, field.h_dim))


def needs_legacy(field, t: Tensor | None, d: Tensor | None) -> bool:
    """Returns whether a call needs ``legacy_forward``.

    It does with ``time_cond: false``, with ``dim_in_out``, and when ``t`` or ``d`` comes per token.

    Part of ``CFMTrafo_x.forward``, which hands such a call to ``legacy_forward``.
    """
    return field._legacy_opts or t.shape[-1] != 1 or (d is not None and d.shape[-1] != 1)


def legacy_forward(
    field,
    x: Tensor,
    mask: Tensor,
    attn_mask: Tensor,
    types: Tensor,
    pdgids: Tensor,
    t: Tensor | None = None,
    d: Tensor | None = None,
    z: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Predicts the velocity of every token, with any of the options.

    ``t`` / ``d`` per token (B, L) are used as given. Per event (B or 1, 1) they condition the generated
    (``mask == 1``) tokens, and the conditioning tokens get ``t = 1, d = 0``. With ``time_cond: false`` every
    token gets the one learned ``global_cond`` instead. Arguments and result as in ``CFMTrafo_x.forward``, without
    ``pack``.

    Used for running networks with superseded options, such as those of one-step models (``CFMTrafo_x.forward``).

    Raises:
        NotImplementedError: the network has ``energy_feats`` or ``cond_pool``, which this does not run.
    """
    if field.energy is not None or field.cond_pool is not None:
        raise NotImplementedError("energy_feats and cond_pool do not go with a time per token, time_cond: false or "
                                  "dim_in_out: the legacy forward would leave them out.")
    B, L = x.shape[:2]
    K = 0 if field.geom is None else field.geom.K
    n_lat = int(field.lat_dim > 0)
    n_pre = n_lat + K          # prepended tokens: [latent, geometry x K], then the sequence
    per_event = field.time_cond and t.shape[-1] == 1 and (d is None or d.shape[-1] == 1)
    c_gen     = None
    if not field.time_cond:
        cond = field.global_cond.expand(B, -1)
    else:
        c_con = field._time_emb(t.new_ones(1, 1), None if d is None else d.new_zeros(1, 1)).expand(B, 1, -1)
        if per_event:
            c_gen = field._time_emb(t, d).expand(B, 1, -1)
            cond  = torch.where((mask == 1).unsqueeze(-1), c_gen, c_con)
        else:
            cond = field._time_emb(t, d)

    entry = field._table_entry(mask, types, pdgids)
    embd  = field._embed(x, entry)
    if field.time_cond:
        embd = embd + cond
    if field.geom is not None:
        tok = field.geom().to(embd.dtype).expand(B, -1, -1)
        if field.time_cond:
            c_tok = c_con.expand(B, K, -1)
            tok = tok + c_tok
            cond = torch.cat((c_tok, cond), dim=1)
        embd = torch.cat((tok, embd), dim=1)
        if field.geom.hide_scalars:
            attn_mask = attn_mask.clone()
            attn_mask[:, field.scalar_tokens] = False
        attn_mask = torch.cat((attn_mask.new_ones(B, K), attn_mask), dim=1)
    if n_lat:
        tok = field.lat_in(z.to(embd.dtype)).unsqueeze(1)
        if field.time_cond:
            if c_gen is None:  # per-token t: the event's t is that of its generated tokens
                gen_any = (mask == 1).any(-1, keepdim=True)
                pick = lambda a, fill: torch.where(
                    gen_any, a.masked_fill(mask != 1, -torch.inf).amax(-1, keepdim=True), fill)
                c_gen = field._time_emb(pick(t, 1.0), None if d is None else pick(d, 0.0))   # (B, 1, h_dim)
            c_lat = c_gen.expand(B, 1, -1)
            tok = tok + c_lat
            cond = torch.cat((c_lat, cond.expand(B, -1, -1)), dim=1)
        embd = torch.cat((tok, embd), dim=1)
        attn_mask = torch.cat((attn_mask.new_ones(B, 1), attn_mask), dim=1)

    if per_event and field._per_event_cond:
        generated = F.pad(mask == 1, (K, 0), value=False)       # the geometry tokens condition
        generated = F.pad(generated, (n_lat, 0), value=True)    # the latent token is generated
        cond      = per_event_condition(cond, c_con, c_gen, generated)

    # project_in / project_out: identities unless dim_in_out is set
    embd = field.vf.emb_dropout(field.vf.project_in(embd))
    h = field.vf.project_out(field.vf.attn_layers(
        embd, mask=attn_mask, condition=cond))
    v = field._read_out(h[:, n_pre:], mask == 1, entry)
    return (v, field.lat_out(h[:, 0])) if n_lat else v
