"""Keep offline collection independent of the native AgentServer transport."""
from importlib.util import find_spec
import locale
import os
from unittest.mock import create_autospec

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--native-agent-registration",
        action="store_true",
        help="Use real ObsycFramework registration for integration checks.",
    )


def pytest_configure(config: pytest.Config) -> None:
    # Action modules register at import time, before fixtures can run. The
    # docs-only CI environment intentionally has no ObsycFramework installed.
    if config.getoption("--native-agent-registration") or find_spec("obsyc") is None:
        return

    from obsyc.agent.agent_server import AgentServer

    # Keep the real decorators, handler constructors and Obsyc registries.
    # Only replace the two calls that initialize the native transport.
    # unittest.patch.stopall() in individual tests must not end this session scope.
    overrides = pytest.MonkeyPatch()
    config.add_cleanup(overrides.undo)
    for method in ("register_custom_action", "register_custom_recognition"):
        offline = create_autospec(getattr(AgentServer, method), return_value=True)
        overrides.setattr(AgentServer, method, staticmethod(offline))


@pytest.fixture(scope="session", autouse=True)
def files_need_not_outlast_a_power_cut():
    """The program waits until what it wrote is on the disk. A run of the tests writes thousands of small files, and throws them away."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "fsync", lambda descriptor: None)
        yield


@pytest.fixture(scope="session", autouse=True)
def isolated_clock_root(tmp_path_factory):
    """Keep the developer's saved game server out of offline ledger fixtures."""
    from obsyc.agent.daily import clock

    root = tmp_path_factory.mktemp("game-clock")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(clock, "app_root", lambda: root)
        yield


@pytest.fixture(scope="session", autouse=True)
def speaks_chinese():
    """What the program says does not go by the computer that the tests run on: those of GitHub speak English. A test about another language says so."""
    real = locale.getlocale
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(locale, "getlocale", lambda category=locale.LC_CTYPE: ("zh_CN", "UTF-8") if category == locale.LC_CTYPE else real(category))
        yield
