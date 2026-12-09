"""
Compatibility helpers for PyTorch >= 2.6.

PyTorch 2.6 changed the default of ``torch.load(..., weights_only=None)`` to
``weights_only=True``. The nnU-Net checkpoints used by Comp2Comp (and by
TotalSegmentator v1/v2) store a few numpy objects next to the weights, e.g.
the training metrics in ``plot_stuff`` / ``logging``. nnU-Net calls
``torch.load`` without ``weights_only``, so on torch >= 2.6 loading those
checkpoints fails with::

    _pickle.UnpicklingError: Weights only load failed ...
    Unsupported global: GLOBAL numpy.core.multiarray.scalar was not an
    allowed global by default.

Instead of turning the safe loader off globally (for example with
``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``), we allowlist only the numpy types
that these checkpoints contain.
"""

from typing import List

import numpy as np


def _nnunet_checkpoint_globals() -> List[object]:
    try:  # numpy < 2.0
        from numpy.core.multiarray import scalar
    except ImportError:  # numpy >= 2.0
        from numpy._core.multiarray import scalar

    allowed = [scalar, np.dtype]
    # Unpickling np.dtype("float64") builds an instance of a dtype subclass
    # (numpy.dtype[float64], called numpy.dtypes.Float64DType in numpy >= 1.25),
    # and the weights-only unpickler checks that class too.
    # Only bool and numeric dtypes; the object dtype is deliberately left out.
    for typecode in "?" + np.typecodes["AllInteger"] + np.typecodes["AllFloat"]:
        dtype_class = type(np.dtype(typecode))
        if dtype_class not in allowed:
            allowed.append(dtype_class)
    return allowed


def allow_nnunet_checkpoint_globals() -> None:
    """Let ``torch.load(weights_only=True)`` read nnU-Net checkpoints.

    Safe to call more than once. A no-op on torch versions that do not have
    ``torch.serialization.add_safe_globals`` (torch < 2.4).
    """
    import torch

    add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
    if add_safe_globals is None:
        return
    add_safe_globals(_nnunet_checkpoint_globals())
