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
