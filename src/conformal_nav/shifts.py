"""Traffic distribution shift: more aggressive surrounding drivers, for out-of-distribution stress tests."""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

from conformal_nav.config import load_config


@dataclass(frozen=True)
class TrafficShift:
    """Multipliers on the IDM/MOBIL parameters of every non-ego vehicle (1.0 = nominal)."""

    time_wanted: float = 1.0                   # desired time headway to the leader
    distance_wanted: float = 1.0               # jam distance
    comfort_acc: float = 1.0                   # how hard drivers accelerate
    lane_change_braking_imposed: float = 1.0   # how hard a cut-in may force others to brake
    spike_prob: float = 0.0                    # per vehicle per policy step: sudden brake/accel

    def is_nominal(self) -> bool:
        return self == TrafficShift()


def load_shift(level: str) -> TrafficShift:
    """Load a named shift level from configs/shifts.yaml."""
    return TrafficShift(**load_config("shifts")[level])


class TrafficShiftWrapper(gym.Wrapper):
    """Applies a TrafficShift to surrounding vehicles, including ones spawned mid-episode.

    Parameters are set per vehicle instance: intersection-v0 mutates the IDMVehicle class itself,
    so class-level changes would leak across envs in the same process.
    """

    def __init__(self, env: gym.Env, shift: TrafficShift):
        super().__init__(env)
        self.shift = shift
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)  # spikes are reproducible per episode seed
        obs, info = self.env.reset(seed=seed, options=options)
        self._apply_params()
        return obs, info

    def step(self, action):
        self._apply_params()
        spiked = self._inject_spikes()
        obs, reward, terminated, truncated, info = self.env.step(action)
        for v, spiked_speed, target_speed, comfort_acc in spiked:
            v.COMFORT_ACC_MAX = comfort_acc
            if v.target_speed == spiked_speed:  # don't undo a yield imposed by road regulation
                v.target_speed = target_speed
        info["spikes"] = len(spiked)
        return obs, reward, terminated, truncated, info

    def _others(self) -> list[IDMVehicle]:
        return [v for v in self.env.unwrapped.road.vehicles if isinstance(v, IDMVehicle)]

    def _apply_params(self) -> None:
        s = self.shift
        for v in self._others():
            if getattr(v, "_shifted", False):
                continue
            v.TIME_WANTED = v.TIME_WANTED * s.time_wanted
            v.DISTANCE_WANTED = v.DISTANCE_WANTED * s.distance_wanted
            v.COMFORT_ACC_MAX = v.COMFORT_ACC_MAX * s.comfort_acc
            v.LANE_CHANGE_MAX_BRAKING_IMPOSED = (
                v.LANE_CHANGE_MAX_BRAKING_IMPOSED * s.lane_change_braking_imposed
            )
            v._shifted = True

    def _inject_spikes(self) -> list[tuple]:
        """Override a few vehicles' IDM targets for one policy step (~1 s)."""
        if self.shift.spike_prob <= 0:
            return []
        spiked = []
        for v in self._others():
            if self._rng.random() >= self.shift.spike_prob:
                continue
            original = (v.target_speed, v.COMFORT_ACC_MAX)
            if self._rng.random() < 0.5:
                # IDM free-road term saturates at -ACC_MAX; nonzero since merge-v0's reward divides by it
                v.target_speed = 1.0
            else:
                v.target_speed = v.lane.speed_limit
                v.COMFORT_ACC_MAX = v.ACC_MAX
            spiked.append((v, v.target_speed, *original))
        return spiked
