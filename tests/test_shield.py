import numpy as np
import pytest

from conformal_nav.config import load_config
from conformal_nav.envs import make_env
from conformal_nav.evaluation import evaluate
from conformal_nav.predictor import MIN_ERROR_SCALE, ErrorScaleGRU, TrajectoryGRU, save_predictor
from conformal_nav.shield import SafetyShield, boxes_overlap, ego_path
from conformal_nav.trajectories import TrajectoryRecorder

TIMES = np.array([0.4, 0.8, 1.2, 1.6, 2.0])


def test_ego_path_follows_lane_at_speed():
    env = make_env(load_config("merge"))
    env.reset(seed=0)
    ego = env.unwrapped.vehicle
    pos, _ = ego_path(ego, "IDLE", TIMES, lane_change_time=1.5)
    travelled = pos[-1, 0] - ego.position[0]
    assert travelled == pytest.approx(ego.speed * 2.0, rel=0.1)
    brake, _ = ego_path(ego, "BRAKE", TIMES, lane_change_time=1.5, brake_delta=6.0)
    assert brake[-1, 0] < pos[-1, 0]


def test_boxes_overlap_respects_lateral_gap():
    ego = np.zeros((1, 2)), np.zeros(1)
    same_lane = np.array([[[4.0, 0.0]]])
    next_lane = np.array([[[0.0, 4.0]]])
    no_margin = np.zeros((1, 2))
    assert boxes_overlap(*ego, same_lane, np.zeros(1), no_margin).all()
    assert not boxes_overlap(*ego, next_lane, np.zeros(1), no_margin).any()
    # A 2.5 m cross-track margin (> 4 m gap - 2 m of half-widths) makes it a conflict.
    assert boxes_overlap(*ego, next_lane, np.zeros(1), np.array([[0.0, 2.5]])).all()


@pytest.mark.parametrize("mode,normalized", [("point", False), ("split", False), ("aci", False),
                                             ("aci", True)])
def test_shield_returns_valid_actions(tmp_path, mode, normalized):
    pcfg = load_config("predictor")
    n_future = len(pcfg["future"])
    predictor_dir = tmp_path / "predictor"
    predictor_dir.mkdir()
    save_predictor(TrajectoryGRU(n_future=n_future, hidden=8), predictor_dir / "merge_gru.pt")
    save_predictor(ErrorScaleGRU(n_future=n_future, hidden=8), predictor_dir / "merge_error_scale.pt")
    np.savez(predictor_dir / "merge_conformal.npz", scale=np.ones((5, 2)), q=2.0, alpha=0.1,
             gamma=0.005, calib_scores=np.linspace(0, 3, 50),
             q_norm=2.0, calib_scores_norm=np.linspace(0, 3, 50))

    env = TrajectoryRecorder(make_env(load_config("merge")), pcfg["sample_every"])
    shield = SafetyShield(lambda o: 3, env, "merge", mode, run_dir=tmp_path,  # policy: FASTER
                          normalized=normalized)
    m = evaluate(shield, env, "merge", n_episodes=1, seed=0)
    assert m["episodes"] == 1
    assert shield.decisions > 0 and 0.0 <= shield.intervention_rate <= 1.0


def test_error_scale_model_is_positive():
    x = np.random.default_rng(0).normal(size=(6, 5, 4)).astype(np.float32)
    scales = ErrorScaleGRU(n_future=5, hidden=8).predict(x)
    assert scales.shape == (6, 5, 2) and (scales >= MIN_ERROR_SCALE).all()


def test_boxes_overlap_accepts_per_vehicle_widths():
    ego = np.zeros((1, 2)), np.zeros(1)
    next_lane = np.array([[[0.0, 4.0]], [[0.0, -4.0]]])
    widths = np.array([[[0.0, 0.0]], [[0.0, 2.5]]])  # only the second vehicle is uncertain
    assert boxes_overlap(*ego, next_lane, np.zeros(2), widths).all()
    assert not boxes_overlap(*ego, next_lane[:1], np.zeros(1), widths[:1]).any()
