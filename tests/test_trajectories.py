import numpy as np
import torch

from conformal_nav.config import load_config
from conformal_nav.envs import make_env
from conformal_nav.predictor import TrajectoryGRU, constant_velocity
from conformal_nav.trajectories import TrajectoryRecorder, extract_windows, to_local, to_world


def test_local_frame_roundtrip():
    origin = np.array([10.0, -5.0, 3.0, 4.0, np.arctan2(4.0, 3.0)])
    pts = np.array([[12.0, -1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    local = to_local(pts, origin)[:, :2]
    np.testing.assert_allclose(to_world(local, origin), pts[:, :2], atol=1e-9)
    # The vehicle's own velocity points along +x in its frame.
    vel = to_local(origin[None], origin)[0, 2:4]
    np.testing.assert_allclose(vel, [np.hypot(3, 4), 0.0], atol=1e-9)


def test_recorder_samples_at_sub_step_rate():
    cfg = load_config("merge")
    env = TrajectoryRecorder(make_env(cfg), sample_every=3)
    env.reset(seed=0)
    env.step(1)
    # 1 policy step = 15 physics ticks -> 5 samples, plus the one taken at reset.
    assert env.frame == 6
    assert all(len(track) == 6 for track in env.tracks.values())


def test_windows_have_expected_shapes():
    cfg = load_config("merge")
    env = TrajectoryRecorder(make_env(cfg), sample_every=3)
    env.reset(seed=0)
    for _ in range(4):
        env.step(1)
    x, y, frames = extract_windows(env.tracks, env.ego_track, history=5, future=[2, 4], max_distance=200.0)
    assert x.shape[1:] == (5, 4) and y.shape[1:] == (2, 2) and len(x) == len(y) == len(frames) > 0
    # In the vehicle's own frame, the current position is the origin.
    np.testing.assert_allclose(x[:, -1, :2], 0.0, atol=1e-4)


def test_models_output_shapes():
    x = np.random.default_rng(0).normal(size=(8, 5, 4)).astype(np.float32)
    times = np.array([0.4, 0.8, 1.2])
    assert constant_velocity(x, times).shape == (8, 3, 2)
    model = TrajectoryGRU(n_future=3, hidden=16)
    assert model(torch.as_tensor(x)).shape == (8, 3, 2)
