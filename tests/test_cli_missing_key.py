"""A command line run without a Street View key stops with one plain line, never a traceback.

The defect: ``python -m ofs3.run`` and ``python -m ofs3 street`` raised the ``ValueError`` of
``http.require_api_key`` to the user as a raw traceback. ``http.cli_api_key`` turns it into ``SystemExit(text)``.
"""
import pytest

from ofs3.acquisition import http
from ofs3.run import __main__ as run_cli
from ofs3.run import street


@pytest.fixture
def no_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(http, "_env_file_candidates", lambda: [tmp_path / "absent"])
    monkeypatch.delenv(http.config.ENV_API_KEY, raising=False)
    return tmp_path


def _assert_plain_exit(excinfo):
    text = str(excinfo.value.code)
    assert isinstance(excinfo.value.code, str)
    assert text.startswith("ofs3: no API key")
    assert http.config.ENV_API_KEY in text
    assert http.config.ENV_FILE_NAME in text
    assert excinfo.value.__cause__ is None and excinfo.value.__suppress_context__


def test_cli_api_key_exits_plainly(no_key):
    with pytest.raises(SystemExit) as excinfo:
        http.cli_api_key()
    _assert_plain_exit(excinfo)


def test_cli_api_key_returns_the_key(monkeypatch, no_key):
    monkeypatch.setenv(http.config.ENV_API_KEY, "test_value")
    assert http.cli_api_key() == "test_value"


def test_run_command_without_key(no_key):
    with pytest.raises(SystemExit) as excinfo:
        run_cli.main(["48.8815,2.3405", "--out", str(no_key / "out")])
    _assert_plain_exit(excinfo)


def test_street_command_without_key(no_key):
    with pytest.raises(SystemExit) as excinfo:
        street.main(["--from", "48.8815,2.3405", "--to", "48.8820,2.3410", "--side", "left",
                     "--out", str(no_key / "out")])
    _assert_plain_exit(excinfo)
