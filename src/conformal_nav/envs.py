"""Environment factory and scenario-specific success checks."""

import copy
import warnings

import gymnasium as gym
import highway_env  # noqa: F401  (registers intersection-v0, merge-v0, ...)
import numpy as np
from highway_env.vehicle.behavior import IDMVehicle

from conformal_nav.shifts import TrafficShiftWrapper, load_shift

# intersection-v0 is pinned on purpose. Must come after the gymnasium import, which adds its own filter.
warnings.filterwarnings("ignore", message=".*is out of date.*")

# merge-v0 terminates once the ego passes this x-coordinate (end of the merge zone).
MERGE_END_X = 370.0

# intersection-v0 overwrites driver parameters on the shared IDMVehicle class at every reset,
# which would leak into other scenarios created in the same process (e.g. a notebook).
_IDM_DEFAULTS = {k: v for k, v in vars(IDMVehicle).items() if k.isupper()}


class _RestoreDriverDefaults(gym.Wrapper):
    def reset(self, **kwargs):
        for name, value in _IDM_DEFAULTS.items():
            setattr(IDMVehicle, name, value)
        return self.env.reset(**kwargs)


class ProximityPenalty(gym.Wrapper):
    """Reward shaping: penalize ending a step closer than `safe_distance` to any vehicle.

    Gives PPO a dense danger signal instead of only the sparse collision penalty. Affects the
    training reward only; evaluation metrics (collision/completion/timeout) are unchanged.
    """

    def __init__(self, env: gym.Env, weight: float, safe_distance: float):
        super().__init__(env)
        self.weight, self.safe_distance = weight, safe_distance

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        base = self.env.unwrapped
        ego = base.vehicle
        gaps = [np.linalg.norm(v.position - ego.position) for v in base.road.vehicles if v is not ego]
        closeness = max(0.0, 1.0 - min(gaps, default=np.inf) / self.safe_distance)
        return obs, reward - self.weight * closeness, terminated, truncated, info


def make_env(cfg: dict, render_mode: str | None = None, shift: str = "nominal") -> gym.Env:
    """Build a configured highway-env environment, optionally with shifted surrounding traffic."""
    env_config = copy.deepcopy(cfg["env_config"])
    # Without this, highway-env opens a (frozen) pygame window even for rgb_array rendering.
    env_config.setdefault("offscreen_rendering", render_mode != "human")
    kwargs = {"config": env_config, "render_mode": render_mode}
    if cfg.get("max_episode_steps"):
        kwargs["max_episode_steps"] = cfg["max_episode_steps"]
    env = _RestoreDriverDefaults(gym.make(cfg["env_id"], **kwargs))
    if shaping := cfg.get("reward_shaping"):
        env = ProximityPenalty(env, **shaping)

    traffic_shift = load_shift(shift)
    return env if traffic_shift.is_nominal() else TrafficShiftWrapper(env, traffic_shift)


def is_success(env: gym.Env, scenario: str) -> bool:
    """Did the ego finish its task (turn completed / merge zone cleared) without crashing?"""
    base = env.unwrapped
    ego = base.vehicle
    if ego.crashed:
        return False
    if scenario == "intersection":
        return bool(base.has_arrived(ego))
    if scenario == "merge":
        return bool(ego.position[0] > MERGE_END_X)
    raise ValueError(f"Unknown scenario: {scenario}")
