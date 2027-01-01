"""``CornerHist``: corner plots of generated events against the data, as a figure or an animation.

```
a call on                            plots
a batch (f, m, am)                   the model's samples of it against its data; with anim_intermediates an animation
                                     over the solver's states
tokens (B, L, 7 or 8)[, the truth]   them as they are
two tuples of such tokens            an animation, one frame per pair
```

The corner plot shows the outgoing particles' directions, with ``plot_en`` their energy and with ``plot_edep`` their
event's E_dep too. With ``cube`` the particles stand on two cubes below it, the model's on the left, the true ones on
the right.
"""

import shutil

import corner
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

from legofmt.cfm.flow import Flow
from legofmt.data.struct import _F, DataStruct
from legofmt.geometry.geom_trafos import GeomTrafos
from legofmt.viz.plot_geom import plot_cube

plt.rcParams.update({"axes.labelpad": 8, "font.serif": "Computer Modern", "axes.labelsize": 20, "axes.titlesize": 16,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
                     "text.usetex": all(shutil.which(b) for b in ("latex", "dvipng", "gs"))})

MODEL, TRUTH = "#FF9D00", "maroon"   # the colours
CUBE_EVENTS  = 1024                  # a cube shows the first ones


class CornerHist:
    """A corner plot of the outgoing directions, the model in orange and the truth in maroon (module docstring).

    Args:
        config:             the ``Flow``'s ``{"config": ...}`` dict; None: no model, a call plots given tensors.
        figsize:            the figure's size without the cube plots.
        title:              the figure's title; None: no title.
        anim_save_path:     where an animation is saved.
        cube:               also plot the particles on the cube, model and truth side by side (``plot_cube``).
        corner:             plot the corner plot.
        plot_en:            add the outgoing energy channel to the corner plot.
        plot_edep:          add E_dep to the corner plot.
        anim_intermediates: a call on a batch animates the solver's states.
        device:             the model's device.
        cutoff_en:          not read; lego-eval passes it.
    """

    def __init__(self, config: dict | None, figsize=(8, 6), title=None, anim_save_path=None, cube=False, corner=True,
                 plot_en=False, plot_edep=False, anim_intermediates=False, device=None, cutoff_en=None):
        if config is not None:
            self.model = Flow(config).to(device or torch.get_default_device())
            self.model.rc.odeint_conf["return_timesteps"] = anim_intermediates
        self.figsize = figsize
        self.title = title
        self.anim_save_path = anim_save_path
        self.cube, self.corner = cube, corner
        self.plot_en, self.plot_edep = plot_en, plot_edep
        self.anim_intermediates = anim_intermediates
        self.geom_trafos = GeomTrafos()

    def __call__(self, batch, truth=None):
        """Plots ``batch`` (module docstring); returns the figure, or the animation.

        Used for seeing by eye how well generated events match the true ones (notebooks).
        """
        self.make_fig()
        if isinstance(batch, torch.Tensor):   # tokens
            return self.plot_tensors(batch, truth)
        if truth is not None:                 # the tokens of every frame
            return self._animate(lambda i: self.plot_tensors(batch[i], truth[i]), len(batch))
        return self.plot_model(batch)

    def plot_model(self, batch):
        """Samples the ``batch`` and plots the result, or with ``anim_intermediates`` animates the solver's states.

        Used for seeing what a flow generates without having to sample events first (``__call__``).
        """
        sols = self.model(batch)[0]
        if self.anim_intermediates:
            return self._animate(lambda i: self.plot_batch(batch, sols[i]), len(sols))
        return self.plot_batch(batch, sols)

    def plot_batch(self, batch, sols):
        """Plots the model's samples ``sols`` of ``batch`` against the true events of the batch; returns the figure.

        A wrapper around ``plot_tensors``, which takes the true tokens: gets them from ``batch``, with NaN on the
        padding, where ``sols`` has it too.

        Used for seeing generated events next to the true ones of the same batch (``plot_model``).
        """
        truth = torch.where(sols.isnan(), torch.nan, DataStruct.of(batch).f.full)
        return self.plot_tensors(sols, truth)

    def plot_tensors(self, sols, truth=None):
        """Plots the model's tokens ``sols`` and, if given, the true ones; returns the figure.

        Used for comparing any set of generated events with the true ones by eye (e.g. ``__call__``).
        """
        left, right = self.cube_axes
        self._plot_set(sols, left, MODEL)
        if truth is not None:
            self._plot_set(truth, right, TRUTH)
        return self.fig_sup

    def _plot_set(self, tokens, cube_ax, color) -> None:
        """Plots one set of tokens, the model's or the true ones, into the corner plot and onto its cube.

        Part of ``plot_tensors``.
        """
        if self.cube:
            shown = _F(tokens[:CUBE_EVENTS])
            self.make_cube(shown.out_cc, cube_ax, shown.in_cc, color)
        if self.corner:
            self.make_corner(tokens[..., :7], self.fig, color, data_add=_F(tokens).edep)

    # ---- the figure --------------------------------------------------------------------------------------------------

    def make_fig(self) -> None:
        """Builds the figure ``fig_sup`` with its title and legend: ``fig`` for the corner plot, ``cube_axes`` below.

        The first step of ``__call__``.
        """
        both          = self.cube and self.corner
        width, height = self.figsize
        self.fig_sup  = plt.figure(figsize=(width, 2 * height if both else height))
        self.fig_sup.suptitle(self.title, fontsize=20)
        _title, plots = self.fig_sup.subfigures(2, 1, height_ratios=[0.1, 0.9])
        plots.legend(handles=[self.create_handle(MODEL), self.create_handle(TRUTH)],
                     labels=[r"$\mathrm{Model}$", r"$\mathrm{Truth}$"], loc="upper right")

        above, below   = plots.subfigures(2, 1, height_ratios=[0.5, 0.4]) if both else (plots, plots)
        self.fig       = above
        self.cube_axes = (None, None)
        if self.cube:
            self.cube_axes = tuple(below.add_subplot(1, 2, k, projection="3d") for k in (1, 2))

    def create_handle(self, col):
        """Returns the legend's square in the colour ``col``.

        Used for telling the model's points from the true ones in a plot (``make_fig``, ``lego_eval``).
        """
        return Line2D([0], [0], linestyle="None", marker="s", markersize=10, markerfacecolor=col)

    @torch.no_grad()
    def make_corner(self, data_cc, fig, color=MODEL, data_add=None):
        """Plots the outgoing particles of the tokens ``data_cc`` (B, L, 7) into ``fig``; returns the corner plot.

        A wrapper around the ``corner`` package's ``corner.corner``, which draws columns of numbers: converts the
        directions to angles and labels them. ``data_add`` (B,) is each event's E_dep; with ``plot_edep`` it becomes one
        more column, the same number for every particle of the event.

        Used for seeing how well generated directions match the true ones (``_plot_set``, ``lego_eval``).
        """
        out = _F(data_cc).out_p.reshape(-1, 7)
        theta_mom, phi_mom, theta_pos, phi_pos = self.geom_trafos.to_sph(out[:, 1:7]).unbind(-1)
        columns = [(r"$\theta_\mathrm{mom}$", theta_mom, (0.0, torch.pi)),
                   (r"$\phi_\mathrm{mom}$",   phi_mom,   (-torch.pi, torch.pi)),
                   (r"$\theta_\mathrm{pos}$", theta_pos, (0.0, torch.pi)),
                   (r"$\phi_\mathrm{pos}$",   phi_pos,   (-torch.pi, torch.pi))]
        if self.plot_en:
            columns.append((r"$\hat{E}$", out[:, 0].clamp(0.0, 1.0), (-0.2, 1.2)))
        if self.plot_edep:
            edep = data_add.clamp(min=0.0).repeat_interleave(len(out) // len(data_add))
            columns.append((r"$E_\mathrm{dep}$", edep, (-0.2, 1.2)))
        labels, values, ranges = zip(*columns)
        return corner.corner(torch.column_stack(values).cpu().numpy(), bins=99, fig=fig, labelpad=0.01, labels=labels,
                             color=color, max_n_ticks=4, range=ranges)

    @torch.no_grad()
    def make_cube(self, outgoing, ax, incoming, color=MODEL) -> None:
        """Plots the ``outgoing`` and ``incoming`` particles, tokens (..., 7), on the cube in the 3-D axes ``ax``.

        A wrapper around ``plot_cube``, which takes points on the cube: the tokens hold only their directions.

        Used for seeing whether particles leave the cube in the right places (``_plot_set``).
        """
        on_cube = lambda tokens: self.geom_trafos.to_cuboid(tokens[..., 1:7])
        plot_cube(ax, on_cube(outgoing), on_cube(incoming), color)

    def _animate(self, draw, frames: int) -> FuncAnimation:
        """Returns the animation whose frame ``i`` is ``draw(i)``, saved to ``anim_save_path`` if there is one.

        A wrapper around matplotlib's ``FuncAnimation``. Shared by ``__call__`` and ``plot_model``.
        """
        def frame(i):
            for axis in self.fig.get_axes():   # blank the previous frame, on whose axes this one is drawn
                axis.clear()
            return draw(i)

        anim = FuncAnimation(self.fig_sup, frame, frames=frames, interval=100, repeat_delay=2000, blit=False)
        if self.anim_save_path:
            anim.save(self.anim_save_path, writer="pillow")
        return anim
