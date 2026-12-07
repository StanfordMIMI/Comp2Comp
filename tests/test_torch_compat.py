"""Tests for comp2comp.utils.torch_compat.

Run with: python -m pytest tests/test_torch_compat.py
"""

import pickle
from collections import OrderedDict

import numpy as np
import pytest
import torch

from comp2comp.utils.torch_compat import allow_nnunet_checkpoint_globals

HAS_WEIGHTS_ONLY = hasattr(torch.serialization, "add_safe_globals")


def _save_nnunet_style_checkpoint(path):
    # Same layout as nnU-Net v1 (model_final_checkpoint.model) and
    # nnU-Net v2 (checkpoint_final.pth): weights plus numpy training metrics.
    checkpoint = {
        "epoch": 1000,
        "state_dict": OrderedDict(
            [("conv.weight", torch.zeros(2, 1, 3, 3)), ("conv.bias", torch.zeros(2))]
        ),
        "plot_stuff": ([0.5], [0.4], [], [np.float64(0.9)]),
        "best_stuff": (0, np.float32(0.1), np.float64(0.2), 0),
        "logging": {"mean_fg_dice": [np.float64(0.8)]},
    }
    torch.save(checkpoint, path)
    return checkpoint


class _NotAllowed:
    pass


@pytest.mark.skipif(not HAS_WEIGHTS_ONLY, reason="torch < 2.4")
def test_nnunet_checkpoint_loads_with_weights_only(tmp_path):
    path = tmp_path / "model_final_checkpoint.model"
    expected = _save_nnunet_style_checkpoint(path)

    allow_nnunet_checkpoint_globals()
    loaded = torch.load(path, map_location=torch.device("cpu"), weights_only=True)

    assert loaded["epoch"] == 1000
    assert torch.equal(
        loaded["state_dict"]["conv.weight"], expected["state_dict"]["conv.weight"]
    )
    assert loaded["plot_stuff"][3][0] == pytest.approx(0.9)
    assert loaded["best_stuff"][1] == pytest.approx(0.1)


@pytest.mark.skipif(not HAS_WEIGHTS_ONLY, reason="torch < 2.4")
def test_default_torch_load_matches_nnunet_call(tmp_path):
    # nnU-Net calls torch.load(fname, map_location=...) with no weights_only.
    # On torch >= 2.6 that means weights_only=True.
    path = tmp_path / "checkpoint_final.pth"
    _save_nnunet_style_checkpoint(path)

    allow_nnunet_checkpoint_globals()
    loaded = torch.load(path, map_location=torch.device("cpu"))

    assert loaded["logging"]["mean_fg_dice"][0] == pytest.approx(0.8)


@pytest.mark.skipif(not HAS_WEIGHTS_ONLY, reason="torch < 2.4")
def test_other_globals_are_still_rejected(tmp_path):
    path = tmp_path / "untrusted.pth"
    torch.save({"obj": _NotAllowed()}, path)

    allow_nnunet_checkpoint_globals()
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)


def test_allowlist_can_be_called_twice():
    allow_nnunet_checkpoint_globals()
    allow_nnunet_checkpoint_globals()


def test_importing_comp2comp_registers_allowlist():
    import comp2comp  # noqa: F401  (runs setup_environment())

    if not hasattr(torch.serialization, "get_safe_globals"):
        pytest.skip("torch < 2.5")
    names = {
        f"{g.__module__}.{g.__qualname__}"
        for g in torch.serialization.get_safe_globals()
        if not isinstance(g, tuple)
    }
    assert "numpy.dtype" in names
