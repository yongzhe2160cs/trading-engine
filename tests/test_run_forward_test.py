import argparse

import pytest

from run_forward_test import MAX_DURATION_HOURS, duration_hours_arg


@pytest.mark.parametrize("value", ["0", "1.5", str(MAX_DURATION_HOURS)])
def test_duration_hours_accepts_bounded_values(value):
    assert duration_hours_arg(value) == float(value)


@pytest.mark.parametrize("value", ["-1", "nan", "inf", str(MAX_DURATION_HOURS + 1), "bad"])
def test_duration_hours_rejects_invalid_values(value):
    with pytest.raises(argparse.ArgumentTypeError, match="duration-hours"):
        duration_hours_arg(value)
