"""Recording surrounding-vehicle trajectories and turning them into prediction samples."""

from pathlib import Path

import gymnasium as gym
import numpy as np

from conformal_nav.envs import make_env
from conformal_nav.policies import make_rule_policy

# Per-sample state layout: x, y, vx, vy, heading (world frame).
STATE_DIM = 5

# split name -> (seed group, traffic shift). Train/calib are nominal; tests cover every shift.
SPLITS = {
    "train": ("train", "nominal"),
    "calib": ("calib", "nominal"),
    "test_nominal": ("test", "nominal"),
    "test_mild": ("test", "mild"),
    "test_severe": ("test", "severe"),
}


class TrajectoryRecorder(gym.Wrapper):
    """Logs every vehicle's state at a fixed sub-step rate by hooking the road's physics step.

    The agent acts at 1 Hz but physics runs at 15 Hz; sampling inside the step gives
    finer-grained trajectories than the decision rate. Reused online by the safety shield.
    """

    def __init__(self, env: gym.Env, sample_every: int):
        super().__init__(env)
        self.sample_every = sample_every
        self.tracks: dict = {}       # vehicle -> list[(frame, state)]
        self.ego_track: dict = {}    # frame -> ego (x, y)
        self.frame = 0
        self.episode = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.tracks, self.ego_track, self.frame, self._tick = {}, {}, 0, 0
        self.episode += 1
        road = self.env.unwrapped.road
        physics_step = road.step

        def recording_step(dt):
            physics_step(dt)
            self._tick += 1
            if self._tick % self.sample_every == 0:
                self._record()

        road.step = recording_step  # instance attribute shadows Road.step for this episode
        self._record()
        return obs, info

    def _record(self) -> None:
        base = self.env.unwrapped
        ego = base.vehicle
        self.ego_track[self.frame] = ego.position.copy()
        for v in base.road.vehicles:
            if v is ego:
                continue
            state = (*v.position, *v.velocity, v.heading)
            self.tracks.setdefault(v, []).append((self.frame, np.array(state)))
        self.frame += 1


def to_local(states: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Express positions/velocities relative to `origin` (x, y, vx, vy, heading): origin at 0, heading +x."""
    c, s = np.cos(-origin[4]), np.sin(-origin[4])
    rot = np.array([[c, -s], [s, c]])
    pos = (states[..., :2] - origin[:2]) @ rot.T
    vel = states[..., 2:4] @ rot.T
    return np.concatenate([pos, vel], axis=-1)


def to_world(local_pos: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Inverse of `to_local` for positions."""
    c, s = np.cos(origin[4]), np.sin(origin[4])
    rot = np.array([[c, -s], [s, c]])
    return local_pos @ rot.T + origin[:2]


def extract_windows(
    tracks: dict, ego_track: dict, history: int, future: list[int], max_distance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice tracks into (history -> future) samples in each vehicle's own frame.

    Returns X: (N, history, 4) past [x, y, vx, vy], Y: (N, len(future), 2) future positions,
    and the frame index at which each prediction is made.
    """
    xs, ys, ts = [], [], []
    horizon = max(future)
    for samples in tracks.values():
        frames = np.array([f for f, _ in samples])
        states = np.stack([s for _, s in samples])
        # Vehicles can vanish mid-episode (intersection exits), so only use contiguous runs.
        breaks = np.flatnonzero(np.diff(frames) != 1) + 1
        for run_f, run_s in zip(np.split(frames, breaks), np.split(states, breaks)):
            for i in range(history - 1, len(run_f) - horizon):
                origin = run_s[i]
                ego_pos = ego_track.get(run_f[i])
                if ego_pos is None or np.linalg.norm(origin[:2] - ego_pos) > max_distance:
                    continue
                xs.append(to_local(run_s[i - history + 1 : i + 1], origin))
                ys.append(to_local(run_s[[i + k for k in future]], origin)[:, :2])
                ts.append(run_f[i])
    if not xs:
        return (np.zeros((0, history, 4), np.float32), np.zeros((0, len(future), 2), np.float32),
                np.zeros(0, np.int64))
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32), np.array(ts)


def collect_dataset(cfg: dict, pcfg: dict, seeds: range, shift: str = "nominal") -> dict:
    """Drive the rule-based policy (with random exploration) and collect prediction samples.

    Returns arrays x, y plus `episode` and `frame` per sample, so the samples can be replayed
    in time order (needed for online calibration).
    """
    scenario = cfg["scenario"]
    env = TrajectoryRecorder(make_env(cfg, shift=shift), pcfg["sample_every"])
    policy = make_rule_policy(env, scenario)
    rng = np.random.default_rng(seeds[0])
    parts = {"x": [], "y": [], "episode": [], "frame": []}
    for episode, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated):
            explore = rng.random() < pcfg["explore_prob"]
            action = int(rng.integers(env.action_space.n)) if explore else policy(obs)
            obs, _, terminated, truncated, _ = env.step(action)
        x, y, frames = extract_windows(
            env.tracks, env.ego_track, pcfg["history"], pcfg["future"], pcfg["max_distance"]
        )
        parts["x"].append(x)
        parts["y"].append(y)
        parts["frame"].append(frames)
        parts["episode"].append(np.full(len(x), episode))
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_split(cfg: dict, pcfg: dict, split: str, data_dir: Path, recollect: bool = False) -> dict:
    """Load a cached dataset split, collecting it first if needed."""
    path = Path(data_dir) / f"{cfg['scenario']}_{split}.npz"
    if path.exists() and not recollect:
        with np.load(path) as data:
            if "episode" in data:  # caches from before timing metadata are recollected
                return dict(data)
    group, shift = SPLITS[split]
    start = pcfg["seed_base"][group]
    seeds = range(start, start + pcfg["episodes"][group])
    data = collect_dataset(cfg, pcfg, seeds, shift=shift)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    print(f"collected {split:<13} {len(data['x']):>7} samples from {len(seeds)} episodes", flush=True)
    return data
