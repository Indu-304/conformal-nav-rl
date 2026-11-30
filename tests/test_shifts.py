import numpy as np
import pytest
from highway_env.vehicle.behavior import IDMVehicle

from conformal_nav.config import load_config
from conformal_nav.envs import make_env
from conformal_nav.shifts import TrafficShift, TrafficShiftWrapper, load_shift


def _others(env):
    return [v for v in env.unwrapped.road.vehicles if isinstance(v, IDMVehicle)]


def test_nominal_is_unwrapped():
    env = make_env(load_config("merge"), shift="nominal")
    assert not isinstance(env, TrafficShiftWrapper)


@pytest.mark.parametrize("scenario", ["intersection", "merge"])
def test_shift_scales_driver_params_per_vehicle(scenario):
    nominal = make_env(load_config(scenario))
    nominal.reset(seed=0)
    base_headway = _others(nominal)[0].TIME_WANTED

    env = make_env(load_config(scenario), shift="severe")
    env.reset(seed=0)
    shift = load_shift("severe")
    for v in _others(env):
        assert v.TIME_WANTED == pytest.approx(base_headway * shift.time_wanted)
    # Class attributes stay untouched, so other envs in the process are unaffected.
    assert IDMVehicle.TIME_WANTED == base_headway


def test_spikes_are_reproducible():
    cfg = load_config("merge")

    def rollout():
        env = TrafficShiftWrapper(make_env(cfg), TrafficShift(spike_prob=0.5))
        env.reset(seed=3)
        spikes, speeds = [], []
        for _ in range(5):
            _, _, terminated, truncated, info = env.step(1)
            spikes.append(info["spikes"])
            speeds.append([v.speed for v in _others(env)])
            if terminated or truncated:
                break
        return spikes, speeds

    spikes_a, speeds_a = rollout()
    spikes_b, speeds_b = rollout()
    assert spikes_a == spikes_b and sum(spikes_a) > 0
    for a, b in zip(speeds_a, speeds_b):
        np.testing.assert_allclose(a, b)


def test_leader_brake_targets_vehicle_ahead_of_ego():
    env = TrafficShiftWrapper(make_env(load_config("merge")), TrafficShift(leader_brake_prob=1.0))
    env.reset(seed=0)
    for _ in range(15):
        leader = env._ego_leader(max_gap=40.0)
        _, _, terminated, truncated, info = env.step(1)
        if leader is not None:
            assert info["spikes"] == 1
            return
        if terminated or truncated:
            break
    pytest.fail("ego never had a leader within 40 m")
