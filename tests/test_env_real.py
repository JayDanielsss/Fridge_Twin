"""The fill-twin environment on the real dataset (outputs/dataset, read-only): replay is exact, fail states match #1."""

from pathlib import Path

import numpy as np
import pytest

from fridge_twin.env import OBS_CHANNELS, DatasetEpisodes, EnvConfig, FillEnv, ReplayBackend, ReplayPolicy

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "outputs" / "dataset"
CONSTANTS = REPO / "outputs" / "actuators" / "constants.csv"

pytestmark = pytest.mark.skipif(not (DATASET / "train.parquet").exists() or not CONSTANTS.exists(),
                                reason="outputs/dataset or outputs/actuators/constants.csv not built")


@pytest.fixture(scope="module")
def eps():
    return DatasetEpisodes(DATASET)


def _replay(eps, eid):
    ep = eps.get(eid)
    env = FillEnv(ReplayBackend(), eps, EnvConfig.from_constants(CONSTANTS))
    obs, info = env.reset(options={"episode": eid})
    pol, got, infos, done = ReplayPolicy(ep), [obs["obs"]], [info], False
    while not done:
        obs, _, term, trunc, info = env.step(pol(env.t + 1))
        got.append(obs["obs"])
        infos.append(info)
        done = term or trunc
    return ep, np.vstack(got), infos


def _episode_of(eps, fill_id):
    d = eps.data
    return d.loc[d["lbl__fill_id"] == fill_id, "lbl__episode_id"].dropna().iat[0]


def test_replaying_a_training_episode_reproduces_the_recording(eps):
    eid = _episode_of(eps, "F005")                          # a hold episode of top-ups with no overfill
    ep, got, infos = _replay(eps, eid)
    assert infos[-1]["t"] == len(ep) - 1                    # ran to the end (truncated, not terminated)
    np.testing.assert_array_equal(got, ep.frame[list(OBS_CHANNELS)].to_numpy(np.float32))
    assert all(i["interlock_tripped"] == [] for i in infos)


def test_replay_ends_on_the_overfill_the_labels_record(eps):
    eid = _episode_of(eps, "F003")                          # F003: a top-up that reached Heat-Ex Top (#1: overfill)
    ep, _, infos = _replay(eps, eid)
    last = infos[-1]
    assert "overfill" in last["fault_labels"]["fail_states"]
    assert ep.frame["lbl__fill_id"].iat[last["t"]] == "F003"


def test_cold_fills_reaching_heatex_top_are_not_overfills(eps):
    for fid in ("F001", "F045", "F049"):                    # cold fills ending at Heat-Ex Top
        ep, _, infos = _replay(eps, _episode_of(eps, fid))
        fill_steps = [i for i in infos if ep.frame["lbl__fill_id"].iat[i["t"]] == fid]
        assert fill_steps and not any("overfill" in i["fault_labels"]["fail_states"] for i in fill_steps), fid


def test_no_target_warm_in_2024_recoveries(eps):
    d = eps.data
    recoveries = sorted(d.loc[d["lbl__boiloff_id"].notna(), "lbl__episode_id"].dropna().unique())
    assert recoveries                                      # the episodes with boil-off cooling in them
    for eid in recoveries:
        _, _, infos = _replay(eps, eid)
        assert not any("target_warm" in i["fault_labels"]["fail_states"] for i in infos), eid
