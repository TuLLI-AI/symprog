# type: ignore
import pytest

from . import reference


@pytest.fixture(params=reference.WMC_BACKENDS)
def solver_backend(request, monkeypatch):
    """Runs a test once per solver backend that supports weighted inference, by switching the
    backend used by `reference.build` and `reference.new_solver`. Opt in with
    `pytestmark = pytest.mark.usefixtures("solver_backend")`."""
    monkeypatch.setattr(reference, "STYPE", request.param)
    return request.param


def pytest_collection_modifyitems(items):
    ## weighted inference with pysat is experimental (and warns when compiling)
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is not None and callspec.params.get("solver_backend") == "pysat":
            item.add_marker(pytest.mark.filterwarnings("ignore::symprog.ExperimentalWarning"))
