"""Real-data fixtures: everything is built from the current code into pytest's tmp dirs, never into outputs/."""

import pytest

from fridge_twin import sources as S

try:
    ROOT = S.data_root()
except FileNotFoundError:
    ROOT = None


@pytest.fixture(scope="session")
def logbook_cache(tmp_path_factory):
    """A per-session logbook export cache (the repo's outputs/ is never written)."""
    if ROOT is None:
        pytest.skip("Data_Analaysis store not available")
    return tmp_path_factory.mktemp("logbook_cache")


@pytest.fixture(scope="session")
def real_dataset(tmp_path_factory, logbook_cache):
    """The L06-L08 dataset, built once per session from the current code: (out dir, paths)."""
    from fridge_twin.dataset.build import build_dataset
    out = tmp_path_factory.mktemp("ds")
    return out, build_dataset(ROOT, ["L06", "L07", "L08"], out, cache_dir=logbook_cache)


@pytest.fixture(autouse=True)
def _priors_not_fitted_params(tmp_path_factory, monkeypatch):
    """Tests run on the grey-box priors: a fitted outputs/greybox/params.json (#41) must not change their numbers.
    Tests of the file itself pass an explicit path."""
    from fridge_twin.greybox import params
    monkeypatch.setattr(params, "DEFAULT_PATH", tmp_path_factory.getbasetemp() / "no_params.json")
