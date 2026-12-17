"""Reject mislabelled or incomplete inputs before publishing an ep710 report."""
import copy
import json
from pathlib import Path

import pytest

from generate_ep710_report import RELEASE_SHA256, check_results


@pytest.fixture
def recorded():
    path = Path(__file__).parent / "reports" / "ep710_test135" / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_ep710_provenance_and_complete_comparisons(recorded):
    check_results(recorded, RELEASE_SHA256)
    assert recorded["steps"] == 100
    assert recorded["draws"] == 4
    for name, metrics in recorded["tasks"].items():
        if name.startswith("sr_"):
            assert {"unet", "fno_4x_zeroshot"} <= metrics.keys()
        elif name.startswith("sensors_"):
            assert "fno_sensors" in metrics
        else:
            assert "unet_inpaint" in metrics
        for metric in metrics.values():
            assert len(metric["per_case_rmse_mean"]) == 9
            assert sum(metric["per_case_rmse_mean"].values()) / 9 == pytest.approx(metric["rmse_k"]["mean"])


@pytest.mark.parametrize("problem", ["epoch", "sha256", "missing_task", "duplicate", "time", "count"])
def test_ep710_rejects_invalid_records(recorded, problem):
    data = copy.deepcopy(recorded)
    provenance = data["provenance"]
    if problem in ("epoch", "sha256"):
        provenance["checkpoints"]["prior"][problem] = 497 if problem == "epoch" else "000"
    elif problem == "missing_task":
        data["tasks"].pop("inpaint_stripe")
    elif problem == "duplicate":
        metadata = provenance["samples"]["metadata"]
        metadata[1] = metadata[0]
    elif problem == "time":
        data["tasks"]["sr_2x"]["adap_dps"]["seconds_per_frame"] *= 0.25
    else:
        data["tasks"]["sensors_fixed8"]["adap_dps"]["n_samples"] = 9
    with pytest.raises(ValueError):
        check_results(data, RELEASE_SHA256)
