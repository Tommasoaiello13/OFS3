"""Exit code of ``python -m ofs3`` after a run that buys or composes.

A script that calls the command must be able to tell a run that produced at least one orthophoto from a run that
produced none: 0 when one target or more ended ``OK``, 1 when every target ended otherwise or no target was found.
"""
from types import SimpleNamespace

from ofs3.run.__main__ import exit_code


def _t(status):
    return SimpleNamespace(status=status)


def test_one_ok_target_is_success():
    assert exit_code([_t("OK"), _t("VIEW_NOT_MAIN")]) == 0


def test_no_ok_target_is_failure():
    assert exit_code([_t("VIEW_NOT_MAIN"), _t("NO_FACADE")]) == 1


def test_no_target_is_failure():
    assert exit_code([]) == 1


def test_no_compose_counts_targets_that_passed_the_readings():
    assert exit_code([_t("PENDING")], composed=False) == 0
    assert exit_code([_t("PENDING")]) == 1
