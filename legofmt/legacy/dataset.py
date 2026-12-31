"""Superseded dataset inputs: the padded tensors and the raw particles.

A packed file (``data/load/packed.py``) holds a dataset without its padding. A legacy dataset is the padded
tensors ``(f, m, am[, edep_layers])``: a ``data_prepped.pt`` file, the same tuple in memory, or a raw dict that is cut
and prepped on the spot. ``PaddedData`` holds them and has the accessors of a ``PackedData``; ``load_dataset`` returns
one for these inputs.

An older packed file stores three fields as ``rows`` / ``pad_row`` / ``prefix_row``; ``rename_old_fields`` gives them
the names ``PackedData`` has (``tokens`` / ``pad_token`` / ``prefix_token``).
"""

import torch
from torch import Tensor

from legofmt.compat import edep_margin_keys as edep_margin_of   # temporary: compat.py's old name
from legofmt.data.struct import DataStruct, layout_of, n_prefix, set_layout
from legofmt.data.write.cut import GetLEGOData
from legofmt.data.write.norm import DataPrep
from legofmt.rng import fixed_shuffle


OLD_PACKED_FIELDS = {"rows": "tokens", "pad_row": "pad_token", "prefix_row": "prefix_token"}


def rename_old_fields(d: dict) -> dict:
    """Returns a packed file's dict with the keys of ``OLD_PACKED_FIELDS`` renamed to the fields of ``PackedData``.

    Used for loading older packed datasets without converting them first (``PackedData.from_dict``).
    """
    return {OLD_PACKED_FIELDS.get(k, k): v for k, v in d.items()}


class PaddedData(DataStruct):
    """A wrapper around the padded tensors of a whole dataset that gives them the accessors of a ``PackedData``.

    So everything that loads a packed file loads an old padded one too.
    """

    pdgid = None   # the exact PDG ids: only a packed file has them

    @classmethod
    def read(cls, data: dict | tuple, prep, frac: float | None, device, *, from_file: bool, **cut_args) -> "PaddedData":
        """Constructs the dataset from the padded tensors or from raw particles.

        Used for training and testing on datasets from before the packed format (``load_dataset``).

        Args:
            data:     the padded tensors ``(f, m, am[, edep_layers])``, stored in MeV; or a raw dict, which is cut
                (``GetLEGOData``, taking ``cut_args``) and prepped here.
            prep:     the ``DataPrep``: padded tensors go through its ``norm_e``, raw particles through its ``prep``.
                None: the padded tensors are read as stored. A ``prep`` without ``norm_e`` is called on the padded
                tensors.
            frac:     keep this fraction of the events, the same random ones every run.
            device:   of the raw particles' result and of ``frac``'s generator.
            from_file: the tensors come fresh from a file. Nobody else holds them, so ``norm_e`` writes into them, and
                their outgoing energy is on the legacy log scale. False: tensors that ``DataPrep.prep`` wrote, every
                energy in MeV.

        Raises:
            ValueError: a raw dict without a ``prep``.
        """
        if isinstance(data, dict):   # raw particles
            if prep is None:
                raise ValueError(
                    "load_dataset(dict, ...) requires `prep` (e.g. DataPrep(config)); "
                    "GetLEGOData yields raw particles without the prefix tokens."
                )
            data = prep(GetLEGOData(device=device, **cut_args)(data))
        elif prep is not None:   # a padded file stores the outgoing energy on the legacy log scale
            data = (prep.norm_e(data, inplace=from_file, out_energy_mev=not from_file) if hasattr(prep, "norm_e")
                    else prep(data))
        self = cls(*data)
        if frac and frac < 1.0:   # the same events every run
            self = self[fixed_shuffle(len(self), device)[:int(len(self) * frac)]]
        return self

    @property
    def data(self) -> "PaddedData":
        return self

    @property
    def tokens(self) -> Tensor:
        return self.f.full.view(-1, 8)   # with the prefix and the padding: pdgid 0

    @property
    def pdgids(self) -> Tensor:
        return self.tokens[:, 7]

    @property
    def in_pdgid(self) -> Tensor:
        return self.incoming[:, 7]

    @property
    def n_out(self) -> Tensor:
        return self.am.out_p.sum(-1)

    @property
    def cut_after_incoming(self) -> DataStruct:
        return self.trim(n_prefix() + 1)

    @property
    def edep(self) -> Tensor:
        return self.f.edep

    def cond(self, name: str) -> Tensor:
        return self.f.cond(name)

    @property
    def incoming(self) -> Tensor:
        return self.f.in_p[..., 0, :]

    def species_counts(self, ptypes: Tensor) -> Tensor:
        pid = self.f.out_p[..., -1]  # one species at a time: all S at once is an (N, max_out, S) compare
        return torch.stack([(pid == p).sum(1) for p in ptypes], -1).to(torch.int16)


def edep_excess_from_data(config: dict) -> None:
    """Fills ``model_conf.edep_excess_mev`` from the dataset's tokens, in place.

    For a model with ``edep_margin`` on a dataset whose meta.json lacks ``edep_excess_max_mev``: its padded file is
    read. A config without ``edep_margin``, or with ``edep_excess_mev`` set, is left as it is.

    Used for training on older datasets, which do not say how large a deposit can get (``_complete_flow``).
    """
    model_conf = config["model_conf"]
    if edep_margin_of(model_conf)[0] and "edep_excess_mev" not in model_conf:
        set_layout(*layout_of(model_conf))
        f = torch.load(f"{config['dl_conf']['lds_args']['data']}/data_prepped.pt", map_location="cpu", mmap=True)[0]
        model_conf["edep_excess_mev"] = DataPrep.edep_excess_max(f)
