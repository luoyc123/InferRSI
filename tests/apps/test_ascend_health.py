"""Board sampling only, with synthetic devices and caller-provided policies."""

import pytest

from inferrsi.apps.host.platforms.ascend import (
    Sample,
    _npu_smi_records,
    _parse_npu_smi_devices,
    allow_request,
    parse_sample,
    read_sample,
)

SPLIT = "| 1 | AscendXYZ | OK | 125.0 56 0 / 0 |"
COMBINED = "| 0 910B3 | OK | 75.0 32 0 / 0 |"


def test_split_and_combined_devices_ignore_process_lines():
    table = "\n".join([SPLIT, COMBINED, "| 1 | 345 | python | 500 |"])
    assert parse_sample(table, "0") == Sample("OK", 32)
    assert parse_sample(table, "1") == Sample("OK", 56)
    assert _npu_smi_records(table) == [
        {"id": "1", "name": "AscendXYZ"},
        {"id": "0", "name": "910B3"},
    ]


@pytest.mark.parametrize("text", ["", SPLIT + "\n" + SPLIT, SPLIT.replace("56", "N/A")])
def test_missing_thermal_data_rejected(text):
    with pytest.raises(ValueError):
        parse_sample(text, "1")


def test_policy_distinguishes_cooldown_and_stop():
    policy = dict(start_below=50, stop_at=70)
    assert allow_request(Sample("OK", 49), **policy)
    assert not allow_request(Sample("OK", 50), **policy)
    for bad in [Sample("Alarm", 40), Sample("Unknown", 0), Sample("OK", 70)]:
        with pytest.raises(RuntimeError):
            allow_request(bad, **policy)
    with pytest.raises(ValueError):
        allow_request(Sample("OK", 49), start_below=70, stop_at=50)


def test_qualification_keeps_board_identity_and_health():
    assert _parse_npu_smi_devices(SPLIT.replace("OK", "Alarm")) == [
        {"id": "1", "npu_id": "1", "chip_id": "0", "name": "AscendXYZ", "health": "ALARM"}
    ]
    with pytest.raises(ValueError):
        read_sample("1", timeout=0)
