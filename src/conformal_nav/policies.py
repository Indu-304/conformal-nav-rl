"""Rule-based driving policies used as non-learned baselines.

They read vehicle positions/velocities from the simulator. That is the same information the
Kinematics observation exposes to the RL agent, just without normalisation.
"""

import gymnasium as gym
import numpy as np


def _action(env: gym.Env, name: str) -> int:
    return env.unwrapped.action_type.actions_indexes[name]


class IntersectionYieldPolicy:
    """Gap acceptance at an unsignalized crossroad.

    The ego goes (FASTER) if it can clear the conflict zone before any other vehicle reaches it.
    Otherwise it keeps approaching at reduced speed and stops at the entry to wait for a gap.
    Once inside the box, it commits.
    """

    def __init__(
        self,
        env: gym.Env,
        zone_radius: float = 13.0,
        clear_speed: float = 10.0,
        stop_distance: float = 6.0,
    ):
        self.env = env
        self.zone_radius = zone_radius      # box half-width (~11 m) + margin
        self.clear_speed = clear_speed      # assumed avg speed while crossing from a stop
        self.stop_distance = stop_distance  # start braking to a stop this far before the zone

    def _gap_is_safe(self, ego, vehicles) -> bool:
        ego_dist = np.linalg.norm(ego.position)
        t_ego_clear = (ego_dist + self.zone_radius) / max(ego.speed, self.clear_speed)
        for v in vehicles:
            if v is ego:
                continue
            dist = np.linalg.norm(v.position)
            approaching = np.dot(v.velocity, -v.position) > 0
            if not approaching and dist > 5.0:  # leaving the box
                continue
            if v.lane_index[0] == ego.lane_index[0] and dist > ego_dist:  # follower in our lane
                continue
            t_arrive = max(dist - self.zone_radius, 0.0) / max(v.speed, 0.1)
            if t_arrive < t_ego_clear:
                return False
        return True

    def __call__(self, obs) -> int:
        base = self.env.unwrapped
        ego = base.vehicle
        if ego.lane_index[0].startswith("ir") or self._gap_is_safe(ego, base.road.vehicles):
            return _action(self.env, "FASTER")
        if np.linalg.norm(ego.position) - self.zone_radius > self.stop_distance:
            return _action(self.env, "SLOWER" if ego.speed > 6.0 else "IDLE")  # creep up
        return _action(self.env, "SLOWER")


class MergeCourtesyPolicy:
    """Highway courtesy: move left to make room for on-ramp traffic, keep a safe time headway."""

    def __init__(self, env: gym.Env, headway: float = 1.5, lane_gap: float = 20.0):
        self.env = env
        self.headway = headway      # seconds to the leader before braking
        self.lane_gap = lane_gap    # metres of free space required to change lane

    def _gap_ok(self, lane_index) -> bool:
        base = self.env.unwrapped
        front, rear = base.road.neighbour_vehicles(base.vehicle, lane_index)
        x = base.vehicle.position[0]
        front_ok = front is None or front.position[0] - x > self.lane_gap
        rear_ok = rear is None or x - rear.position[0] > self.lane_gap
        return front_ok and rear_ok

    def __call__(self, obs) -> int:
        base = self.env.unwrapped
        ego = base.vehicle
        front, _ = base.road.neighbour_vehicles(ego, ego.lane_index)
        if front is not None:
            gap = front.position[0] - ego.position[0]
            if gap < self.headway * ego.speed:
                return _action(self.env, "SLOWER")

        _from, _to, lane_id = ego.lane_index
        if lane_id == 1:  # right lane, next to the merge
            left = (_from, _to, 0)
            if self._gap_ok(left):
                return _action(self.env, "LANE_LEFT")
        return _action(self.env, "IDLE")


RULE_POLICIES = {"intersection": IntersectionYieldPolicy, "merge": MergeCourtesyPolicy}


def make_rule_policy(env: gym.Env, scenario: str):
    return RULE_POLICIES[scenario](env)
