"""``CornerHist`` draws the particles of the events it is given, and none of their conditioning tokens."""

import torch
from mpl_toolkits.mplot3d.art3d import Path3DCollection

from legofmt.data.struct import _F
from legofmt.viz.corner_hist import CornerHist
from test_helpers import _fake_batch, _tiny_config


def test_each_cube_shows_all_particles_of_its_own_events() -> None:
    """The model's on the left, also those beyond the longest true event, and the true ones on the right."""
    made, truth = _fake_batch(B=4, L=12).f.full, _fake_batch(B=4, L=9).f.full
    _F(truth).in_cc[..., 4:7] = torch.tensor([1.0, 0.0, 0.0])
    plots = CornerHist(None, cube=True, corner=False)
    plots(made, truth)
    for ax, tokens in zip(plots.cube_axes, (made, truth)):
        outgoing, incoming = (drawn for drawn in ax.collections if isinstance(drawn, Path3DCollection))
        assert len(outgoing.get_offsets()) == _F(tokens).out_cc[..., 0].numel()
        x_in = -torch.stack([torch.as_tensor(axis) for axis in incoming._offsets3d], dim=-1)   # drawn where they enter
        torch.testing.assert_close(x_in.float(), _F(tokens).in_cc[..., 4:7].reshape(-1, 3))


def test_the_config_it_is_given_stays_as_it_is() -> None:
    """Else every model built from it later returns the solver's states instead of its samples."""
    config = _tiny_config()
    plots = CornerHist(config, anim_intermediates=True, device="cpu")
    assert plots.model.rc.odeint_conf["return_timesteps"]
    assert "return_timesteps" not in config["config"].get("odeint_conf", {})
