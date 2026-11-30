"""Prediction-based safety shield with deterministic, split-conformal, or adaptive (ACI) margins."""

from pathlib import Path

import numpy as np
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.kinematics import Vehicle

from conformal_nav.config import load_config
from conformal_nav.conformal import AdaptiveConformal, tube_scores
from conformal_nav.predictor import axis_errors, load_predictor
from conformal_nav.trajectories import TrajectoryRecorder, to_local, to_world

MODES = ("point", "split", "aci")
HALF_L, HALF_W = Vehicle.LENGTH / 2, Vehicle.WIDTH / 2


def _is_follower(ego, state, max_heading_diff: float = np.pi / 6) -> bool:
    """Is this vehicle behind the ego, in its lane, driving the same way? The ego cannot avoid
    such a vehicle by braking, so it should not block braking options."""
    rel = state[:2] - ego.position
    along = rel @ ego.direction
    lateral = abs(ego.direction[0] * rel[1] - ego.direction[1] * rel[0])
    same_way = np.cos(state[4] - ego.heading) > np.cos(max_heading_diff)
    return along < -Vehicle.LENGTH and lateral < Vehicle.WIDTH and same_way


def _install_brake_hook(ego):
    """Let the shield override the ego's discrete speed command with an emergency brake target."""
    discrete_act = ego.act
    ego._brake_target = None

    def act(action=None):
        if ego._brake_target is None:
            return discrete_act(action)
        ego.target_speed = ego._brake_target
        return ControlledVehicle.act(ego, None)  # bypass the discrete speed levels

    ego.act = act
    return ego


def ego_path(ego, action: str, times: np.ndarray, lane_change_time: float,
             brake_delta: float = 6.0, dt: float = 0.05):
    """Roll the ego forward under a meta-action: positions (K, 2) and headings (K,).

    Mirrors highway-env's controllers: speed relaxes to the action's target speed with time
    constant TAU_ACC, the ego follows its route, and lane changes blend laterally.
    """
    if action in ("FASTER", "SLOWER"):
        idx = ego.speed_to_index(ego.speed) + (1 if action == "FASTER" else -1)
        target_speed = ego.index_to_speed(int(np.clip(idx, 0, len(ego.target_speeds) - 1)))
    elif action == "BRAKE":
        target_speed = max(0.0, ego.speed - brake_delta)
    else:
        target_speed = ego.target_speed

    net = ego.road.network
    route = list(ego.route or [])  # next_lane mutates the route
    lane_index = ego.lane_index
    lane = net.get_lane(lane_index)
    s, lat0 = lane.local_coordinates(ego.position)

    target_index = ego.target_lane_index
    if action in ("LANE_LEFT", "LANE_RIGHT"):
        candidate = (*lane_index[:2], lane_index[2] + (-1 if action == "LANE_LEFT" else 1))
        if candidate in net.side_lanes(lane_index):
            target_index = candidate
    target = net.get_lane(target_index)
    lat_goal = lane.local_coordinates(target.position(target.local_coordinates(ego.position)[0], 0))[1]

    positions, headings = [], []
    speed, t = ego.speed, 0.0
    for t_k in times:
        while t < t_k - 1e-9:
            speed += ControlledVehicle.KP_A * (target_speed - speed) * dt
            s += max(speed, 0.0) * dt
            t += dt
            while s > lane.length:
                nxt = net.next_lane(lane_index, route=route, position=lane.position(lane.length, 0))
                if nxt == lane_index:
                    break  # end of the network: extrapolate along the last lane
                s -= lane.length
                lane_index, lane = nxt, net.get_lane(nxt)
        lat = lat0 + (lat_goal - lat0) * min(1.0, t_k / lane_change_time)
        positions.append(lane.position(s, lat))
        headings.append(lane.heading_at(s))
    return np.array(positions), np.array(headings)


def boxes_overlap(ego_pos, ego_heading, centers, headings, half_widths) -> np.ndarray:
    """Does the ego footprint overlap any other vehicle's inflated box, per horizon? -> (K,)

    ego_pos (K, 2), ego_heading (K,); centers (N, K, 2); headings (N,) tube axes;
    half_widths (K, 2) shared or (N, K, 2) per vehicle, tube inflation (along, cross).
    Footprints are combined conservatively on the other vehicle's axes (Minkowski sum of
    oriented boxes).
    """
    hw = np.broadcast_to(half_widths, centers.shape)
    c, s = np.cos(-headings)[:, None], np.sin(-headings)[:, None]
    d = ego_pos[None] - centers
    dx = np.abs(c * d[..., 0] - s * d[..., 1])
    dy = np.abs(s * d[..., 0] + c * d[..., 1])
    rel = ego_heading[None] - headings[:, None]
    ext_x = np.abs(np.cos(rel)) * HALF_L + np.abs(np.sin(rel)) * HALF_W
    ext_y = np.abs(np.sin(rel)) * HALF_L + np.abs(np.cos(rel)) * HALF_W
    hit = (dx < HALF_L + ext_x + hw[..., 0]) & (dy < HALF_W + ext_y + hw[..., 1])
    return hit.any(axis=0)


class SafetyShield:
    """Filters a policy's actions: if the ego's short-horizon path enters any predicted tube,
    fall back to a more cautious action (IDLE, then SLOWER). If nothing is fully safe, take the
    candidate whose path stays clear the longest.

    mode="point": GRU forecast, no uncertainty margin.
    mode="split": tube sized by split conformal on nominal calibration data (fixed).
    mode="aci":   tube sized by Adaptive Conformal Inference, updated online as outcomes arrive.
    normalized:   scale each vehicle's tube by its own predicted forecast error instead of one
                  global size (normalized conformal prediction).
    """

    def __init__(self, policy, env: TrajectoryRecorder, scenario: str, mode: str, run_dir="runs",
                 backup=None, trust_backup: bool = False, normalized: bool = False):
        """backup: optional fallback controller (Simplex). If trust_backup, its action is executed
        as soon as the policy's action is unsafe; otherwise it is tried first and also checked."""
        assert mode in MODES, mode
        self.policy, self.env, self.mode = policy, env, mode
        self.backup, self.trust_backup = backup, trust_backup
        self.normalized = normalized
        pcfg, self.scfg = load_config("predictor"), load_config("shield")
        sim_hz = env.unwrapped.config["simulation_frequency"]
        self.future = pcfg["future"]
        self.history = pcfg["history"]
        self.max_distance = pcfg["max_distance"]
        self.times = np.array(self.future) * pcfg["sample_every"] / sim_hz
        self.n_check = self.scfg["check_horizons"]

        run_dir = Path(run_dir) / "predictor"
        self.predictor = load_predictor(run_dir / f"{scenario}_gru.pt")
        calib = np.load(run_dir / f"{scenario}_conformal.npz")
        self.scale = calib["scale"]
        suffix = "_norm" if normalized else ""
        self.q_split = float(calib[f"q{suffix}"])
        self.aci = AdaptiveConformal(calib[f"calib_scores{suffix}"], float(calib["alpha"]),
                                     self.scfg["aci_gamma"])
        self.error_model = load_predictor(run_dir / f"{scenario}_error_scale.pt") if normalized else None
        self.ignore_followers = self.scfg.get("ignore_followers", False)

        actions = env.unwrapped.action_type.actions
        self.action_names = actions
        self.action_index = {name: i for i, name in actions.items()}
        # BRAKE is not a policy action: it is sent as SLOWER and enforced by the brake hook.
        self.fallback = [a for a in self.scfg["fallback"] if a in self.action_index or a == "BRAKE"]
        self.brake_delta = self.scfg["brake_delta"]
        self._ego = None
        self.decisions = self.interventions = 0
        self._episode = None
        self._pending = []
        self.last = {}

    def reset_stats(self) -> None:
        self.decisions = self.interventions = 0

    @property
    def intervention_rate(self) -> float:
        return self.interventions / max(self.decisions, 1)

    def quantile(self) -> float:
        return {"point": 0.0, "split": self.q_split, "aci": self.aci.quantile()}[self.mode]

    def __call__(self, obs) -> int:
        if self.env.episode != self._episode:
            self._episode, self._pending = self.env.episode, []
        if self.mode == "aci":
            self._score_pending()

        q = self.quantile()
        centers, headings, scales = self._forecast(q)
        half_widths = q * scales[..., : self.n_check, :]

        proposed = self.policy(obs)
        ego = self.env.unwrapped.vehicle
        if ego is not self._ego:
            self._ego = _install_brake_hook(ego)
        # Candidates from least to most cautious; the policy's own choice comes first.
        backup = [self.action_names[self.backup(obs)]] if self.backup else []
        candidates = list(dict.fromkeys([self.action_names[proposed]] + backup + self.fallback))
        best, best_key, ego_paths = None, None, {}
        for rank, name in enumerate(candidates):
            pos, head = ego_path(ego, name, self.times[: self.n_check],
                                 self.scfg["lane_change_time"], self.brake_delta)
            ego_paths[name] = pos
            hits = (boxes_overlap(pos, head, centers, headings, half_widths)
                    if len(centers) else np.zeros(self.n_check, bool))
            first_violation = int(np.argmax(hits)) if hits.any() else self.n_check
            if first_violation == self.n_check or (self.trust_backup and backup and name == backup[0]):
                best = name
                break
            # No safe action yet: keep the one that stays clear longest (ties -> more cautious).
            key = (first_violation, rank)
            if best_key is None or key > best_key:
                best, best_key = name, key
        chosen = self.action_index.get(best, self.action_index["SLOWER"])
        ego._brake_target = max(0.0, ego.speed - self.brake_delta) if best == "BRAKE" else None

        self.decisions += 1
        overridden = best != self.action_names[proposed]
        self.interventions += overridden
        self.last = {"centers": centers, "headings": headings, "half_widths": half_widths,
                     "ego_paths": ego_paths, "proposed": self.action_names[proposed],
                     "chosen": best, "override": overridden, "q": q}
        return chosen

    def _forecast(self, q: float):
        """GRU forecasts (world frame) for nearby vehicles; also queues them for ACI scoring.

        Returns tube centers (N, K, 2), tube headings (N,), and error scales: (F, 2) shared, or
        (N, F, 2) per vehicle when normalized.
        """
        rec = self.env
        frame = rec.frame - 1
        ego_pos = rec.ego_track[frame]
        ego = self.env.unwrapped.vehicle
        xs, origins, vehicles = [], [], []
        for v, samples in rec.tracks.items():
            if samples[-1][0] != frame:
                continue  # vehicle left the scene
            states = [s for _, s in samples[-self.history :]]
            states = [states[0]] * (self.history - len(states)) + states  # pad new arrivals
            origin = states[-1]
            if np.linalg.norm(origin[:2] - ego_pos) > self.max_distance:
                continue
            if self.ignore_followers and _is_follower(ego, origin):
                continue
            xs.append(to_local(np.stack(states), origin))
            origins.append(origin)
            vehicles.append(v)
        if not xs:
            return np.zeros((0, self.n_check, 2)), np.zeros(0), self.scale

        x = np.stack(xs).astype(np.float32)
        preds = self.predictor.predict(x)
        scales = self.error_model.predict(x) if self.normalized else self.scale
        if self.mode == "aci":
            per_vehicle = scales if self.normalized else [self.scale] * len(vehicles)
            self._pending += [(v, frame, o, p, q, s)
                              for v, o, p, s in zip(vehicles, origins, preds, per_vehicle)]
        centers = np.stack([to_world(p[: self.n_check], o) for p, o in zip(preds, origins)])
        return centers, np.array([o[4] for o in origins]), scales

    def _score_pending(self) -> None:
        """Score forecasts whose 2 s outcome is now observed, and update ACI."""
        latest = self.env.frame - 1
        still_pending = []
        for v, frame, origin, pred, q, scale in self._pending:
            if frame + max(self.future) > latest:
                still_pending.append((v, frame, origin, pred, q, scale))
                continue
            by_frame = dict(self.env.tracks.get(v, []))
            wanted = [frame + k for k in self.future]
            if not all(f in by_frame for f in wanted):
                continue  # vehicle left before the outcome was observed
            actual = to_local(np.stack([by_frame[f] for f in wanted]), origin)[:, :2]
            score = tube_scores(axis_errors(pred, actual)[None], scale)[0]
            self.aci.update(score <= q)
        self._pending = still_pending
