import pytest
import torch

from lab.blend import blend_state


def test_interpolates_float_tensors():
    t = {"w": torch.tensor([2.0, 4.0], dtype=torch.float16), "step": torch.tensor([7])}
    b = {"w": torch.tensor([0.0, 0.0], dtype=torch.float16), "step": torch.tensor([1])}
    out = blend_state(t, b, 0.25)
    assert out["w"].tolist() == [0.5, 1.0] and out["w"].dtype == torch.float16
    assert out["step"].tolist() == [7]
    assert blend_state(t, b, 1.0)["w"].tolist() == [2.0, 4.0]
    assert blend_state(t, b, 0.0)["w"].tolist() == [0.0, 0.0]


def test_refuses_mismatched_models():
    with pytest.raises(ValueError):
        blend_state({"a": torch.zeros(2)}, {"b": torch.zeros(2)}, 0.5)
    with pytest.raises(ValueError):
        blend_state({"a": torch.zeros(2)}, {"a": torch.zeros(3)}, 0.5)
    with pytest.raises(ValueError):
        blend_state({"a": torch.zeros(2)}, {"a": torch.zeros(2)}, 1.5)
