"""Presentation app (gui/app.py): click a built-in test image, get a real reconstruction and live scores;
the results tab renders from the result files."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "gui" / "app.py")
NEEDED = {0: ["recon/standard/unet_RICE2", "seg/standard/unet_seg_RICE2"], 1: ["recon/standard/unet_RICE1"]}


def _score_table(at):
    return next((d.value for d in at.dataframe if "Image" in getattr(d.value, "columns", [])), None)


def test_start_screen_and_results_tab():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len([b for b in at.button if b.key and b.key.startswith("ex_")]) >= 10      # built-in test images
    assert _score_table(at) is None                                                    # nothing scored yet


@pytest.mark.parametrize("model", [0, 1])
def test_example_click_reconstructs(model):
    if not all((ROOT / "checkpoints" / p / "best.pt").exists() for p in NEEDED[model]):
        pytest.skip("standard checkpoints not available")
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.radio[0].set_value(at.radio[0].options[model]).run()
    next(b for b in at.button if b.key and b.key.startswith("ex_")).click().run()
    assert not at.exception, [e.value for e in at.exception]
    df = _score_table(at)
    assert df is not None and df.Image.tolist() == ["Cloudy input", "Reconstructed"]
    assert (df["MAE ↓"] > 0).all()
