"""Coordinate checks independent of neural weights and conversion fixtures."""

import pytest
import torch
from model.borzoi_convolution import FrozenBorzoiConvolution


def native_cell_features(length):
    return {
        name: torch.arange((length + spec["stride"] - 1) // spec["stride"])
        .float()[None, :, None]
        .expand(-1, -1, spec["channels"])
        for name, spec in FrozenBorzoiConvolution.taps.items()
    }


def test_multiscale_coordinates_preserve_native_cell_phase():
    mapped = FrozenBorzoiConvolution.source_map(
        native_cell_features(1200), 512, 130, 1200
    )
    assert mapped.shape == (1, 130, 3712)
    # Independent expected cells at the first and last observed source base.
    assert mapped[0, 0, [0, 896, 2176]].tolist() == [64, 16, 8]
    assert mapped[0, -1, [0, 896, 2176]].tolist() == [80, 20, 10]


def test_deep_features_reject_old_32_base_flanks():
    with pytest.raises(ValueError, match="Insufficient native context"):
        FrozenBorzoiConvolution.source_map(native_cell_features(664), 32, 600, 664)
    with pytest.raises(ValueError, match="Invalid observed source"):
        FrozenBorzoiConvolution.source_map(native_cell_features(664), -1, 600, 664)
