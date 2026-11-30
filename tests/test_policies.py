import pytest

from conformal_nav.config import load_config
from conformal_nav.envs import make_env
from conformal_nav.evaluation import evaluate
from conformal_nav.policies import make_rule_policy


@pytest.mark.parametrize("scenario", ["intersection", "merge"])
def test_rule_policy_returns_valid_actions(scenario):
    env = make_env(load_config(scenario))
    policy = make_rule_policy(env, scenario)
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        action = policy(obs)
        assert env.action_space.contains(action)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break


def test_merge_rule_is_safer_than_lane_keeping():
    scenario = "merge"
    env = make_env(load_config(scenario))
    rule = evaluate(make_rule_policy(env, scenario), env, scenario, n_episodes=10, seed=0)
    idle = evaluate(lambda o: 1, env, scenario, n_episodes=10, seed=0)
    assert rule["collision_rate"] < idle["collision_rate"]
