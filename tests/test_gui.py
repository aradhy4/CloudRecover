"""Full results browser (gui/app_full.py): every page renders without an exception (Streamlit AppTest, no browser)."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "gui" / "app_full.py")
PAGES = ["Dashboard", "Dataset Explorer", "EDA Dashboard", "Model Performance", "Uncertainty Analysis", "Ablation",
         "Cloud Reconstruction"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, monkeypatch):
    monkeypatch.setenv("CLOUDRECOVER_PAGE", page)
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_reconstruction_runs_inference(monkeypatch):
    """With checkpoints present (smoke profile), the reconstruction page runs the real pipeline and shows a metric
    table computed against the clear reference."""
    root = Path(APP).parents[1]
    if not (root / "checkpoints" / "seg" / "smoke" / "unet_seg_RICE2" / "best.pt").exists():
        pytest.skip("smoke checkpoints not available")
    monkeypatch.setenv("CLOUDRECOVER_PAGE", "Cloud Reconstruction")
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    at.sidebar.selectbox[0].set_value("smoke").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) >= 1 and "CloudRecover" in at.dataframe[0].value.output.tolist()
