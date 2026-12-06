"""Presentation app (gui/app.py): pick a test example, press Reconstruct, get a real reconstruction and scores."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "gui" / "app.py")
NEEDED = {0: ["recon/standard/unet_RICE2", "seg/standard/unet_seg_RICE2"], 1: ["recon/standard/unet_RICE1"]}


def test_start_screen():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(b.label == "Reconstruct" and b.disabled for b in at.button)


@pytest.mark.parametrize("model", [0, 1])
def test_example_reconstruction(model):
    if not all((ROOT / "checkpoints" / p / "best.pt").exists() for p in NEEDED[model]):
        pytest.skip("standard checkpoints not available")
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.radio[0].set_value(at.radio[0].options[model]).run()
    next(b for b in at.button if b.key and b.key.startswith("ex_")).click().run()
    next(b for b in at.button if b.label == "Reconstruct").click().run()
    assert not at.exception, [e.value for e in at.exception]
    df = at.dataframe[0].value
    assert df.Image.tolist() == ["Cloudy input", "Reconstructed"]
    assert (df["MAE ↓"] > 0).all()
