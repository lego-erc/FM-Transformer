"""The manifold of older configs, a string: ``"ProductManifold([Euclidean(), Sphere(), Sphere()], (1, 3, 3))"``."""

import warnings

from flow_matching.utils.manifolds import Euclidean, Sphere


def manifold_from_string(spec: str, product: type):
    """Evaluates the spec to its manifold, with a DeprecationWarning.

    ``product`` is the class ``ProductManifold``, an argument because its module (``geometry/product_manifold.py``)
    imports this one.

    Used for loading old configs, which give the manifold as a line of code (``build_manifold``).
    """
    warnings.warn(
        "String manifold specs are deprecated; use a list of factor dicts "
        "([{'name': 'euclidean', 'dim': 3}, ...]).",
        DeprecationWarning,
        stacklevel=3,
    )
    return eval(spec, {"__builtins__": {}}, {"ProductManifold": product, "Euclidean": Euclidean, "Sphere": Sphere})
