"""Validation metrics of the flow: generated against true events of one batch (``ShowerValMetrics``).

```
particle   every outgoing particle as (mom theta, mom phi, energy, pos theta, pos phi)
summary    per event the mean and std of those five, over its e-, its e+ and its gamma separately, and E_dep
both       standardised by the pooled mean / std, then
             MMD   unbiased, Gaussian kernel exp(-|x - y|**2 / bw), bw = the median squared distance
             W1    per feature, mean |sort(x) - sort(y)| at equal N
E_dep      per incoming species: W1, and the generated / true mean on the events with at least two outgoing
           particles (edep_by_primary)
layers     the edep_ae decoder's E_dep layers against the true ones (edep_layer_metrics)
```

Copied from lego-eval (metrics.py and summary.py): legofmt cannot import lego_eval, the import would be circular.
The metrics have two limits. ``standardize`` pools the true and the generated statistics and the MMD bandwidth is
derived per call, so neither number is comparable across runs. The event summary covers only outgoing e-/e+/gamma
(its features are zero for a hadronic run), which is why ``edep_by_primary`` exists.

``val_conf.val_data``, a test set (the scaling study's), lifts both and adds the study's number:

```
batches    each check reads the next limit_val_batches batches of the test set's scored events (no pass-through)
events     GenerateOut's: the flow (Solvers._generate_batch, outside autocast), then generate.finish_flow; the base
           draws keyed on the event, EventRNG(test row, seed 0), every other draw seeded by the batch's place
pool       every metric is over the latest pass of each batch: per batch metrics as their batch-size-weighted mean
MMD**2     signed and unbiased, a generated event never compared with its own true one (mmd2_paired); standardised,
           and bw, by the true set alone                                                         val/mmd2_*, val/w1_*
wass       once the pool holds every batch, the study's Wasserstein yardstick (wasserstein_v2.py), all events and
           per incoming species:                                                     val/wass/final, val/wass/joint
             u(E)     = 1 - ln(E / cut) / ln(E_in / cut), held in [0, 1]       E, E_dep [MeV], cut = meta.json's
             terms    per E_in decade: W1 of u(E_dep); per species with >= WASS_WMIN true particles there W1 of
                      u(E) and SW2 of the direction and of the exit position (final), SW2 of the 8-D (u(E),
                      u(E_dep), direction, exit position) (joint); directions as unit vectors in the beam frame / pi
             excess   (W(gen A, true B) - W_null) / W_null over half splits A, B; W_null = the mean of W(true A,
                      true B) over WASS_NNULL splits (computed once); the mean over a decade's terms, then over the
                      decades, then over WASS_WSPLIT splits
```

The excess depends on the number of events scored: W_null shrinks as 1/sqrt(n), so the number is the study's only on
the study's test set, scored whole.
"""

import torch
import torch.nn.functional as F

from legofmt.data.struct import CHANNELS, _F
from legofmt.geometry.geom_trafos import GeomTrafos
from legofmt.numerics import masked_mean
from legofmt.rng import EventRNG

_GEOM = GeomTrafos()

KIN_NAMES = ["mom_theta", "mom_phi", "energy", "pos_theta", "pos_phi"]
# The incoming species ``edep_by_primary`` splits E_dep by, with their log tags. A superset of any one dataset's:
# a species that is not in a batch is not logged.
PRIMARY_TAGS = {11: "em", -11: "ep", 22: "g", 2212: "p", 2112: "n",
                211: "pip", -211: "pim"}

_TYPES = (11, -11, 22)   # the outgoing species the event summary covers
SUMMARY_FEATURE_NAMES = [
    f"{PRIMARY_TAGS[pid]}_{k}_{stat}"
    for pid in _TYPES
    for stat in ("mean", "std")
    for k in KIN_NAMES
] + ["E_dep"]

# The prefixes of ``edep_by_primary``'s keys. Which of them a rank logs depends on the species and the multiplicities
# its own shard holds, so they must never be logged with sync_dist: the ranks would issue different numbers of
# collectives and NCCL would deadlock.
UNSYNCED_PREFIXES = ("val/w1_edep/", "val/edep_ratio_multi/")


def particle_kinematics(mom, e, pos, active):
    """Returns the five kinematic features (``KIN_NAMES``) of the ``active`` particles, (N, 5)."""
    return _spherical(mom, e, pos)[active]


def event_summary(mom, e, pos, pdgid, active, e_dep):
    """Returns each event's summary, (B, 31): the kinematics' mean and std per species of ``_TYPES``, then E_dep.

    The mean and std run over the event's ``active`` particles of that species; a species the event lacks gives zeros.
    The features are in the order of ``SUMMARY_FEATURE_NAMES``.
    """
    kin  = _spherical(mom, e, pos).unsqueeze(2)                                        # (B, L, 1, F)
    own  = (pdgid.unsqueeze(-1) == pdgid.new_tensor(_TYPES)) & active.unsqueeze(-1)    # (B, L, S): by species
    own  = own.unsqueeze(-1)
    mean = masked_mean(kin, own, dim=1)                                                # (B, S, F)
    std  = torch.sqrt(masked_mean((kin - mean.unsqueeze(1)) ** 2, own, dim=1))
    return torch.cat((torch.stack((mean, std), dim=2).flatten(1), e_dep.unsqueeze(-1)), dim=-1)

def standardize(a, b, by=None):
    """Standardises both sets by the mean and std of ``by``, by default of both pooled.

    Pooled, a model whose samples are too wide raises the std and so lowers its own W1, and every call has its own
    normaliser; ``val_data`` standardises by the true set.
    """
    anchor = torch.cat((a, b), dim=0) if by is None else by
    mu = anchor.mean(0)
    sigma = anchor.std(dim=0).clamp(min=1e-8)
    return (a - mu) / sigma, (b - mu) / sigma


def compute_mmd(X, Y, max_samples=2000):
    """Returns the MMD of two sets under a Gaussian kernel: the root of the unbiased MMD**2, held at 0 or above.

    ```
    MMD**2 = mean_{i != j} k(x_i, x_j) + mean_{i != j} k(y_i, y_j) - 2 mean_{i, j} k(x_i, y_j)
    k(a, b) = exp(-|a - b|**2 / bw),   bw = the median squared distance within the pooled sets
    ```

    Each set is subsampled to ``max_samples`` rows, which bounds the N**2 kernel matrices.
    """
    X, Y = _subsample(X, max_samples), _subsample(Y, max_samples)
    bw = _median_heuristic(torch.cat((X, Y), dim=0))
    k = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / bw)
    Kxx, Kyy, Kxy = k(X, X), k(Y, Y), k(X, Y)
    n, m = X.shape[0], Y.shape[0]
    mmd_sq = (
        (Kxx.sum() - Kxx.diag().sum()) / (n * (n - 1))
        + (Kyy.sum() - Kyy.diag().sum()) / (m * (m - 1))
        - 2 * Kxy.mean()
    )
    return torch.sqrt(mmd_sq.clamp(min=0))


def mmd2_paired(X, Y, max_samples=2000):
    """Returns the MMD**2 of generated ``X`` and true ``Y`` whose row i shares its conditions, unbiased and signed.

    ```
    MMD**2 = mean_{i != j} [k(x_i, x_j) + k(y_i, y_j) - 2 k(x_i, y_j)]
    k(a, b) = exp(-|a - b|**2 / bw),   bw = the median squared distance within Y
    ```

    The cross term drops the pairs (i, i) too: ``x_i`` shares ``y_i``'s conditions, and kept they bias MMD**2 by
    ``-2 Delta / n``. One random subset of ``max_samples`` rows serves both sets, so that the pairs stay aligned.
    """
    keep = torch.randperm(X.shape[0], device=X.device)[:max_samples]
    X, Y = X[keep], Y[keep]
    bw   = _median_heuristic(Y)
    k    = lambda a, b: torch.exp(-torch.cdist(a, b) ** 2 / bw)
    off  = ~torch.eye(X.shape[0], dtype=torch.bool, device=X.device)
    return (k(X, X) + k(Y, Y) - 2 * k(X, Y))[off].mean()


def w1_per_feature(X, Y):
    """Returns the 1-Wasserstein distance per feature of two sets of equal size."""
    return torch.abs(X.sort(0).values - Y.sort(0).values).mean(0)


def edep_by_primary(edep_real, edep_fake, pdgid_in, n_out) -> dict:
    """Computes the accuracy of the E_dep token, split by incoming species.

    ```
    val/w1_edep/<tag>            W1 between the generated and the true E_dep tokens
    val/edep_ratio_multi/<tag>   the generated / true mean on the events with n_out >= 2, given at least 32 of them
    ```

    The second is a ratio, not W1, because the error is a scale error and a ratio reads as a percentage. No other
    metric resolves the incoming species: ``event_summary`` covers outgoing e-/e+/gamma and pools every incoming
    species, so an E_dep error of one incoming species moves none of them (measured: +15% for protons and +20% for
    neutrons at ``n_out >= 4``).

    Args:
        edep_real: (B,), the true E_dep tokens.
        edep_fake: (B,), the generated E_dep tokens.
        pdgid_in:  (B,), the incoming pdgids.
        n_out:     (B,), each event's number of outgoing particles.

    Returns:
        The metrics by log name, for the incoming species of ``PRIMARY_TAGS`` that the batch holds.
    """
    out = {}
    for pid, tag in PRIMARY_TAGS.items():
        sel = pdgid_in == pid
        if not bool(sel.any()):
            continue
        out[f"val/w1_edep/{tag}"] = w1_per_feature(edep_real[sel], edep_fake[sel])
        multi = sel & (n_out >= 2)
        if int(multi.sum()) >= 32:   # enough events for a mean
            out[f"val/edep_ratio_multi/{tag}"] = edep_fake[multi].mean() / edep_real[multi].mean().clamp(min=1e-8)
    return out


def edep_layer_metrics(real: torch.Tensor, fake: torch.Tensor) -> dict:
    """Compares the E_dep layers the ``model_conf.edep_ae`` decoder generates with the true ones.

    ```
    val/layers/mean_ratio    the median over the layers of a layer's generated / true mean deposit
    val/layers/sd_ratio      the median over the layers of a layer's generated / true std of the deposit
    val/layers/depth_ratio   the generated / true mean_depth (the depth counted in layers)
    ```

    The medians run over the layers with a true deposit.

    Args:
        real: (B, n_layers), the true E_dep layers [MeV].
        fake: (B, n_layers), the generated E_dep layers [MeV].
    """
    live = real.mean(0) > 0
    l    = torch.arange(real.shape[1], device=real.device, dtype=real.dtype)   # each layer's depth
    return {
        "val/layers/mean_ratio": (fake.mean(0) / real.mean(0))[live].median(),
        "val/layers/sd_ratio": (fake.std(0) / real.std(0).clamp(min=1e-12))[live].median(),
        "val/layers/depth_ratio": mean_depth(fake, l) / mean_depth(real, l),
    }


def mean_depth(E: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """Returns the energy-weighted depth ``sum_l l E_l / sum_l E_l``, averaged over the events with a deposit.

    ``E`` (B, n_layers), ``l`` (n_layers,) the layers' depths.
    """
    return ((E * l).sum(1) / E.sum(1).clamp(min=1e-12))[E.sum(1) > 0].mean()


# ---- the scaling study's Wasserstein yardstick (scaling_v2_251126/scripts/wasserstein_v2.py) ------------------------

WASS_SPECIES = (22, 11, -11, 2112, 2212, 211, -211)   # one class each; any other species is not scored
WASS_WMIN, WASS_WSPLIT, WASS_NNULL, WASS_NPROJ = 2000, 4, 40, 128   # the study's defaults
# the sliced W2's fixed projections: of the 8-D joint state (seed 0) and of a direction (seed 1)
_PROJ8, _PROJ3 = (F.normalize(torch.randn(WASS_NPROJ, d, generator=torch.Generator().manual_seed(seed),
                                           dtype=torch.float64, device="cpu"), dim=-1) for d, seed in ((8, 0), (3, 1)))


def wass_features(e_in, edep, beam, e_out, mom, pos, pid_out, active, cut: float, n_dec: int) -> dict:
    """Returns the yardstick's features of a batch (module docstring, ``wass``).

    ```
    edep   (B,)     each event's u(E_dep)
    dec    (B,)     its E_in decade: floor(log10(E_in / cut)) - 1, held in [0, n_dec - 1]
    ev     (N,)     each active outgoing particle's event
    sp     (N,)     its species class: its index in WASS_SPECIES, len(WASS_SPECIES) for any other species
    x      (N, 7)   its u(E), direction and exit position, the two as unit vectors in the beam frame / pi
    ```

    Args:
        e_in, edep: (B,), the incoming energy and E_dep [MeV].
        beam:       (B, 3), the incoming direction, a unit vector.
        e_out:      (B, K), the outgoing energies [MeV].
        mom, pos:   (B, K, 3), the outgoing momentum and exit position directions.
        pid_out:    (B, K), the outgoing pdgids.
        active:     (B, K), the outgoing particles.
        cut, n_dec: the test set's cutoff [MeV] and number of E_in decades.
    """
    u     = lambda E, E_in: (1 - torch.log(E.clamp(min=1e-30) / cut) / torch.log(E_in / cut)).clamp(0, 1)
    ref   = torch.where(beam[:, 2:3].abs() > 0.9, beam.new_tensor([1.0, 0, 0]), beam.new_tensor([0, 0, 1.0]))
    e1    = F.normalize(torch.cross(ref, beam, dim=-1), dim=-1)
    frame = torch.stack((e1, torch.cross(beam, e1, dim=-1), beam), dim=1)   # (B, 3, 3), rows e1, e2, beam
    rot   = lambda v: torch.einsum("bij,bkj->bki", frame, F.normalize(v, dim=-1)) / torch.pi
    x     = torch.cat((u(e_out, e_in.unsqueeze(-1)).unsqueeze(-1).float(), rot(mom), rot(pos)), dim=-1)
    hit   = pid_out.unsqueeze(-1) == pid_out.new_tensor(WASS_SPECIES)
    sp    = torch.where(hit.any(-1), hit.int().argmax(-1), len(WASS_SPECIES))
    ev    = torch.arange(len(e_in), device=e_in.device).unsqueeze(-1).expand_as(active)
    dec   = (torch.log10(e_in / cut).floor() - 1).clamp(0, n_dec - 1)
    return {"edep": u(edep, e_in).float(), "dec": dec.to(torch.int8),
            "ev": ev[active].int(), "sp": sp[active].to(torch.int8), "x": x[active]}


def wass_excess(G: dict, T: dict, sel: torch.Tensor, n_dec: int, null: torch.Tensor | None = None) -> tuple:
    """Returns the yardstick of generated ``G`` against true ``T`` on the events ``sel`` (module docstring, ``wass``).

    ``G`` and ``T`` are ``wass_features`` of the same events in one order: G's event i is made on T's event i's
    conditions. The terms are those the true events support: a species' only in a decade with WASS_WMIN of its true
    particles. Split s halves ``sel``'s events as the study does (seed 100 + s).

    Args:
        null: the distances ``wass_excess(T, T, sel, n_dec)`` returns; None: this call computes them, over WASS_NNULL
            splits.

    Returns:
        ``(final, joint, dist)``: the excess per split, and the distances (splits, terms).
    """
    terms = _wass_terms(T, sel, n_dec)
    idx   = sel.nonzero().squeeze(-1)
    dist  = torch.stack([_distances(G, T, *_halves(idx, s), terms)
                         for s in range(WASS_NNULL if null is None else WASS_WSPLIT)])
    w0    = (dist if null is None else null).nanmean(0)
    ex    = ((dist - w0) / w0).nan_to_num(0.0)
    dec   = torch.tensor([d for d, _, _ in terms], device=dist.device)
    joint = torch.tensor([kind == "joint" for _, kind, _ in terms], device=dist.device)
    decades = torch.arange(n_dec, device=dist.device).unsqueeze(-1)

    def number(kind):   # the mean over the decades of the mean over a decade's terms, per split
        cell = ((dist == dist) & (w0 > 0) & (joint == kind)).unsqueeze(1) & (dec == decades)   # (S, n_dec, K)
        return masked_mean(masked_mean(ex.unsqueeze(1), cell, dim=-1), cell.any(-1), dim=-1)

    return number(False), number(True), dist


def _pdgids(lego, pid: torch.Tensor) -> torch.Tensor:
    """Returns the PDG ids of ``pid``, which holds vocabulary indices with ``rc.pdgid_is_idx``."""
    return F.pad(lego.pdgids_template.to(pid), (1, 0))[pid.long()] if lego.rc.pdgid_is_idx else pid


class ShowerValMetrics:
    """The metrics of the module docstring: a call generates the batch with the model and returns them by log name.

    Made with a test set's ``meta`` (meta.json), the flow's ``DataPrep`` and the test set's E_dep (``val_data``), it
    pools them instead: ``add`` keeps a batch's under its place in the test set, ``pooled`` returns them over the pool.
    The yardstick takes the true E_dep [MeV] from ``edep_mev`` (N,), not from its token, which is capped at the
    deposit the scale reaches (0.13% of the scaling study's P1 events deposit more).
    """

    def __init__(self, meta: dict | None = None, dp=None, edep_mev: torch.Tensor | None = None) -> None:
        self.dp, self.edep_mev = dp, edep_mev
        # the yardstick's cutoff [MeV] and E_in decades: a fourth once the guns reach 10 GeV (wasserstein_v2.py)
        self.cut, self.n_dec = (meta["cutoff_mev"], 4 if meta["max_energy"] > 1000 else 3) if meta else (None, None)
        self._new, self._pool, self._null = [], {}, None   # this check's batches; key -> latest pass; W_null per group

    def __call__(self, lego, ds_t) -> dict:
        return self._metrics(lego, ds_t, self._generate(lego, ds_t))

    def add(self, lego, ds_t, key: int, rows: torch.Tensor) -> None:
        """Generates the batch as the scaling study does, and keeps its metrics and yardstick features in the pool.

        Args:
            key:  the batch's place in the test set.
            rows: (B,), its events' rows in the test set: they key the base draws (``EventRNG(rows, 0)``).
        """
        from legofmt.main.generate import finish_flow   # generate imports modules, which imports this module
        # as GenerateOut: outside the trainer's autocast; eager, since the solver's row chunks vary from batch to batch
        # and each new shape would cost the training compile (``run.compile``) a CUDA-graph build
        with torch.autocast(ds_t.f.full.device.type, enabled=False), torch.compiler.set_stance("force_eager"):
            sols = lego._generate_batch(ds_t, rng=EventRNG(rows.to(ds_t.f.full.device), 0))[0]
        e_in   = self.dp.pen.from_scalar(ds_t.f.in_mom, ds_t.f.in_energy).norm(dim=-1)
        pid_in = _pdgids(lego, ds_t.f.in_pid.long())
        finish_flow(sols, e_in, pid_in, lego.rc.exclude_absorbed & ~ds_t.am.out_p.any(-1), self.dp)
        metrics = self._metrics(lego, ds_t, sols.nan_to_num(0.0), paired=True)
        edep    = (self.edep_mev[rows.cpu()].to(sols.device).double(),
                   self.dp.denorm_edep_margin(_F(sols).edep.double(), e_in.double(), pid_in))
        feats   = [self._wass_features(lego, tok, ed, ds_t.am.out_p, e_in, pid_in)
                   for tok, ed in zip((ds_t.f.full, sols), edep)]
        self._new.append((key, len(ds_t), {k: float(v) for k, v in metrics.items()}, *feats, pid_in.int().cpu()))

    def pooled(self, n_batches: int, device) -> dict:
        """Returns every metric over the pool, after adding this check's batches of every rank.

        A metric is the batch-size-weighted mean over the batches that have it; the yardstick comes once the pool
        holds all ``n_batches``, on ``device``, its null computed the first time.
        """
        new, self._new = self._new, []
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            every = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(every, new)
            new = [b for rank in every for b in rank]
        self._pool.update((b[0], b[1:]) for b in new)
        parts = [self._pool[k] for k in sorted(self._pool)]   # (events, metrics, true and generated features, pid_in)
        out = {}
        for name in dict.fromkeys(k for p in parts for k in p[1]):   # edep_by_primary's keys: not in every batch
            has = [(p[0], p[1][name]) for p in parts if name in p[1]]
            out[name] = sum(n * v for n, v in has) / sum(n for n, _ in has)
        if len(parts) < n_batches:
            return out
        T, G = (_joined([p[i] for p in parts], device) for i in (2, 3))
        pid  = torch.cat([p[4] for p in parts]).to(device)
        groups = {"": torch.ones_like(pid, dtype=torch.bool),
                  **{f"/{PRIMARY_TAGS.get(int(p), int(p))}": pid == p for p in pid.unique()}}
        if self._null is None:   # the true events' alone: the same on every check
            self._null = {tag: wass_excess(T, T, sel, self.n_dec)[2] for tag, sel in groups.items()}
        for tag, sel in groups.items():
            final, joint, _ = wass_excess(G, T, sel, self.n_dec, self._null[tag])
            out[f"val/wass/final{tag}"], out[f"val/wass/joint{tag}"] = final.mean(), joint.mean()
        return out

    def _metrics(self, lego, ds_t, tokens, paired: bool = False) -> dict:
        """Returns the metrics of the generated ``tokens`` against the batch by log name; ``paired``: ``val_data``'s."""
        gen = _overflow_decoded(_F(tokens))
        active, pdg = ds_t.am.out_p, _pdgids(lego, ds_t.f.out_pid)
        real, fake  = _mom_e_pos(ds_t.f.out_cc), _mom_e_pos(gen.out_p)
        out = {
            **_compare("particle", KIN_NAMES,
                       particle_kinematics(*real, active), particle_kinematics(*fake, active), paired),
            **_compare("summary", SUMMARY_FEATURE_NAMES,
                       event_summary(*real, pdg, active, ds_t.f.edep), event_summary(*fake, pdg, active, gen.edep),
                       paired),
            **edep_by_primary(ds_t.f.edep, gen.edep, _pdgids(lego, ds_t.f.in_pid).long(), active.sum(-1)),
        }
        if getattr(lego, "edep_ae", None) is not None and ds_t.edep_layers is not None:
            out.update(edep_layer_metrics(*_layers_mev(lego, ds_t, gen.edep)))
        return out

    def _wass_features(self, lego, tokens, edep, active, e_in, pid_in) -> dict:
        """Returns ``wass_features`` of the events ``tokens`` (B, L, 8) on the model's scales, whose E_dep is ``edep``
        [MeV], their energies decoded to MeV; on the CPU."""
        tok     = _F(tokens)
        e_in    = e_in.double()
        pid_out = _pdgids(lego, tok.out_pid.nan_to_num(0.0).long())
        e_out   = self.dp.denorm_out_energy(tok.out_energy.double(), e_in.unsqueeze(-1).expand_as(pid_out),
                                            pid_in.unsqueeze(-1).expand_as(pid_out), pid_out)
        feats   = wass_features(e_in, edep, F.normalize(tok.in_mom, dim=-1), e_out, tok.out_mom, tok.out_pos, pid_out,
                                active, self.cut, self.n_dec)
        return {k: v.cpu() for k, v in feats.items()}

    @staticmethod
    def _generate(lego, ds_t):
        """Generates the batch, (B, L, 7), with ``odeint_conf``'s ``step_size`` and ``method`` only.

        Enters and leaves the flow's frame as ``Solvers._forward`` does.
        """
        cfg = lego.rc.odeint_conf
        ds_t, frame = lego._enter_frame(ds_t)
        out = lego.solve(ds_t, x_init=lego.gen_base_wrapper(ds_t), step_size=cfg.get("step_size", 0.04),
                         method=cfg.get("method", "midpoint"))
        return lego._leave_frame(out, ds_t, frame)


# ---- plumbing --------------------------------------------------------------------------------------------------------

def _mom_e_pos(tokens):
    """Returns the momentum, energy and position channels of particle tokens."""
    e, mom, pos, *_ = tokens.tensor_split(CHANNELS, dim=-1)
    return mom, e, pos


def _spherical(mom, e, pos):
    """Returns ``(mom theta, mom phi, energy, pos theta, pos phi)`` per particle."""
    mom_sph = _GEOM.to_sph(F.normalize(mom, dim=-1, eps=1e-8))
    pos_sph = _GEOM.to_sph(F.normalize(pos, dim=-1, eps=1e-8))
    return torch.cat((mom_sph, e, pos_sph), dim=-1)


def _subsample(a, max_samples):
    """Returns at most ``max_samples`` rows of ``a``, a random subset when it has more."""
    return a[torch.randperm(a.shape[0], device=a.device)[:max_samples]] if a.shape[0] > max_samples else a


def _median_heuristic(c, max_samples=2000):
    """Returns the kernel bandwidth: the median squared distance within ``c`` (subsampled)."""
    c = _subsample(c, max_samples)
    D = torch.cdist(c, c) ** 2
    off = ~torch.eye(D.shape[0], dtype=torch.bool, device=c.device)
    return D[off].median().clamp(min=1e-8)


def _compare(tag, names, real, fake, paired: bool = False) -> dict:
    """Returns the MMD and the per-feature W1 of the standardised sets, by log name.

    ``paired`` (``val_data``): standardised by the true set, and the paired MMD**2 (``mmd2_paired``).
    """
    real_s, fake_s = standardize(real, fake, by=real if paired else None)
    mmd = ({f"val/mmd2_{tag}": mmd2_paired(fake_s, real_s)} if paired
           else {f"val/mmd_{tag}": compute_mmd(fake_s, real_s)})
    return {**mmd, **{f"val/w1_{tag}/{n}": w1 for n, w1 in zip(names, w1_per_feature(fake_s, real_s))}}


def _overflow_decoded(gen: _F) -> _F:
    """Holds the generated outgoing energies and E_dep in [0, 1], in place, and returns ``gen``.

    ``to_mev`` and ``denorm_edep_layer`` decode a generated value in the same way. A value near ``-overflow_delta``
    stands for an exact zero of the data: compared raw, such values inflate ``val/mmd_particle`` (4.5x measured).
    """
    gen.out_energy.clamp_(0.0, 1.0)
    gen.edep.clamp_(0.0, 1.0)
    return gen


def _layers_mev(lego, ds_t, gen_edep):
    """Returns ``(true, generated)``, the E_dep layers [MeV], (B, n_layers) each.

    The edep_ae samples the generated ones from the latents the last ``solve`` left and the generated total E_dep.
    """
    dp   = lego._edep_dp
    e_in = dp.pen.from_scalar(ds_t.f.in_mom, ds_t.f.in_energy).norm(dim=-1)
    edep = dp.denorm_edep_margin(gen_edep.float(), e_in.float(), _pdgids(lego, ds_t.f.in_pid))
    fake = lego.edep_ae.sample(lego._edep_latents, edep)
    return dp.denorm_edep_layer(ds_t.edep_layers.float()), fake


def _joined(feats: list, device) -> dict:
    """Joins batches' ``wass_features`` into those of one set of events, on ``device``."""
    first = torch.tensor([0] + [len(f["edep"]) for f in feats[:-1]]).cumsum(0)   # each batch's first event
    return {k: torch.cat([f[k] + o if k == "ev" else f[k] for f, o in zip(feats, first)]).to(device) for k in feats[0]}


def _wass_terms(T: dict, sel: torch.Tensor, n_dec: int) -> list:
    """Returns the yardstick's terms ``(decade, kind, species class)`` the true events ``sel`` support."""
    on = sel[T["ev"]]
    n  = torch.bincount(T["dec"][T["ev"][on]].long() * (len(WASS_SPECIES) + 1) + T["sp"][on].long(),
                        minlength=n_dec * (len(WASS_SPECIES) + 1)).view(n_dec, -1).tolist()
    return [(d, kind, i) for d in range(n_dec)
            for kind, i in [("edep", -1)] + [(k, i) for i in range(len(WASS_SPECIES)) if n[d][i] >= WASS_WMIN
                                             for k in ("E", "dir", "pos", "joint")]]


def _halves(idx: torch.Tensor, s: int) -> tuple:
    """Returns split ``s`` of the events ``idx``: two random halves (seed 100 + s), as the study draws them."""
    perm = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(100 + s)).to(idx.device)]
    h = len(perm) // 2
    return perm[:h], perm[h:2 * h]


def _distances(G: dict, T: dict, A: torch.Tensor, B: torch.Tensor, terms: list) -> torch.Tensor:
    """Returns each term's distance between G's events ``A`` and T's events ``B``, (K,), NaN below 50 points a side.

    Every event and particle counts in its true event's E_in decade.
    """
    in_a   = torch.zeros(len(T["dec"]), dtype=torch.bool, device=A.device).index_fill_(0, A, True)
    in_b   = torch.zeros_like(in_a).index_fill_(0, B, True)
    pa, pb = in_a[G["ev"]], in_b[T["ev"]]                           # the particles of A in G, of B in T
    da, db = T["dec"][G["ev"]], T["dec"][T["ev"]]                   # their decades
    joint  = lambda H, s: torch.cat((H["x"][s, :1], H["edep"][H["ev"][s]].unsqueeze(-1), H["x"][s, 1:]), dim=-1)
    out = []
    for d, kind, i in terms:
        if kind == "edep":
            out.append(_w1(G["edep"][A[T["dec"][A] == d]], T["edep"][B[T["dec"][B] == d]]))
            continue
        sa, sb = pa & (da == d) & (G["sp"] == i), pb & (db == d) & (T["sp"] == i)
        if kind == "E":
            out.append(_w1(G["x"][sa, 0], T["x"][sb, 0]))
        elif kind == "joint":
            out.append(_sw2(joint(G, sa), joint(T, sb), _PROJ8))
        else:
            c = slice(1, 4) if kind == "dir" else slice(4, 7)
            out.append(_sw2(G["x"][sa, c], T["x"][sb, c], _PROJ3))
    return torch.stack(out)


def _quantiles(x: torch.Tensor, y: torch.Tensor) -> tuple:
    """Returns both samples on one grid of min(n_x, n_y, 65536) quantiles, along dim 0."""
    m = min(len(x), len(y), 65536)
    q = (torch.arange(m, device=x.device, dtype=torch.float64) + 0.5) / m
    return (x.sort(0).values[(q * len(x)).long().clamp(max=len(x) - 1)],
            y.sort(0).values[(q * len(y)).long().clamp(max=len(y) - 1)])


def _w1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Returns W1 of two 1-D samples on a common grid of quantiles, float64; NaN below 50 points a side."""
    if len(x) < 50 or len(y) < 50:
        return x.new_tensor(float("nan"), dtype=torch.float64)
    qx, qy = _quantiles(x, y)
    return (qx - qy).abs().mean().double()


def _sw2(x: torch.Tensor, y: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Returns the sliced W2 of two point clouds: the root of the mean over the projections ``P`` of the 1-D W2**2."""
    if len(x) < 50 or len(y) < 50:
        return x.new_tensor(float("nan"), dtype=torch.float64)
    P = P.to(x.device)
    qx, qy = _quantiles(x.double() @ P.T, y.double() @ P.T)
    return ((qx - qy) ** 2).mean().sqrt()
