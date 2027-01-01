"""``plot_cube``: particles on the cube, the 3-D plots below ``CornerHist``'s corner plot."""

import torch
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from torch import Tensor


def plot_cube(ax: Axes, particles: Tensor, incoming: Tensor, color: str) -> None:
    """Draws the edges of the cube with corners at +-1 into the 3-D axes ``ax``, and the particles on it.

    Used for seeing in 3-D where particles leave the cube and which way they fly (``CornerHist.make_cube``).

    Args:
        ax:        the axes, cleared first.
        particles: (..., 6), momentum direction and position; each a point with an arrow along its momentum.
        incoming:  (..., 6), the incoming particles, in red at ``-position``. Their position is where the straight line
            leaves the cube; a line through the centre came in at the opposite point.
        color:     the colour of ``particles``.
    """
    ax.cla()
    ax.add_collection(Line3DCollection(_cube_edges().cpu().numpy(), linestyles="--", colors="k", linewidths=1))

    arrows       = dict(length=1.0, normalize=True, arrow_length_ratio=0.0, zorder=3)
    mom, pos     = particles.movedim(-1, 0).cpu().split(3)
    in_mom, in_x = incoming.movedim(-1, 0).cpu().split(3)
    ax.quiver(*pos.numpy(), *mom.numpy(), color=color, linewidths=1.0, alpha=0.2, **arrows)
    ax.scatter(*pos.numpy(), color=color, zorder=3)
    ax.scatter(*-in_x.numpy(), color="r", zorder=3)
    ax.quiver(*-in_x.numpy(), *in_mom.numpy(), color="r", linewidths=2.0, **arrows)

    ax.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), zlim=(-1.4, 1.4), xlabel="$x$", ylabel="$y$", zlabel="$z$")
    ax.set_box_aspect((1, 1, 1))


def _cube_edges() -> Tensor:
    """Returns the 12 edges of the cube, (12, 2, 3): the pairs of its corners that differ along one axis.

    Part of ``plot_cube``.
    """
    ends    = torch.tensor([-1, 1])
    corners = torch.cartesian_prod(ends, ends, ends)
    pairs   = corners[torch.combinations(torch.arange(8), r=2)]   # (28, 2, 3)
    n_axes  = (pairs[:, 0] != pairs[:, 1]).sum(-1)                # that the two corners differ along
    return pairs[n_axes == 1]
