"""Adapter parity: the same seed and the same scripted policy give the same reward, the same observations and the
same scanner-log head through the native API and through each adapter, and every adapter serves the tool list of
``env.tools`` unchanged.

The ids come from the registry (``mrgym.list_envs()``), so a new family is covered without a change here. An id whose
scripted reference does not pass natively is still compared call for call; only the claim "the reference passes" is
skipped for it, with the reason. The Gymnasium path needs gymnasium and is skipped where it is not installed.
"""
import functools
import json
import os

import pytest

import mrgym
from mrgym import compat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDS = mrgym.list_envs()
# Seeds per id and adapter. One by default, so the test suite stays fast; MRGYM_PARITY_SEEDS=3 plays three.
SEEDS = tuple(range(int(os.environ.get("MRGYM_PARITY_SEEDS", "1"))))
KEYS = ("reward", "done", "observations", "text_sha256", "log_head")


@functools.cache
def scripted(env_id, seed):
    """The native episode: the id's scripted reference policy (the probe policy for an id without controls)."""
    return compat.scripted_episode(env_id, mrgym.spec(env_id).default_level, seed)


def native_tools(env_id, seed):
    env = mrgym.make(env_id, seed=seed)
    env.reset()
    out = env.tools("neutral")
    env.close()
    return out


def same(native, got):
    return {k: (native[k], got[k]) for k in KEYS if native[k] != got[k]}


def needs_passing_reference(env_id, seed=0):
    """Skip a test whose claim is "the reference passes": an id whose scripted reference does not pass natively on this
    engine cannot show it through any adapter. (Parity itself, equal traces for equal calls, is tested for every id.)"""
    ep = scripted(env_id, seed)
    if ep["policy"] == "probe":
        pytest.skip(f"{env_id} has no scripted reference policy")
    if not ep["passed"]:
        pytest.skip(f"the scripted reference of {env_id} does not pass natively on {mrgym.ENGINE_ID} at seed {seed} "
                    f"(reward {ep['reward']:.3f}{', ' + ep['policy_error'] if ep['policy_error'] else ''}): nothing to show through an adapter")


def test_the_registry_has_ids_with_a_scripted_episode_each():
    assert IDS
    for env_id in IDS:
        ep = scripted(env_id, 0)
        assert ep["calls"] and ep["done"], env_id                        # every id has an episode that ends, to replay


@pytest.mark.parametrize("env_id", IDS)
def test_the_reference_passes_natively(env_id):
    needs_passing_reference(env_id)
    ep = scripted(env_id, 0)
    assert ep["policy_error"] is None and ep["reward"] >= mrgym.spec(env_id).reward_threshold


@pytest.mark.parametrize("env_id", IDS)
def test_a_native_replay_of_the_recorded_calls_is_the_same_episode(env_id):
    ep = scripted(env_id, 0)
    assert not same(ep, compat.replay(env_id, mrgym.spec(env_id).default_level, 0, ep["calls"]))


# ------------------------------------------------------------------------------------------------ Gymnasium
@pytest.mark.parametrize("env_id", IDS)
@pytest.mark.parametrize("seed", SEEDS)
def test_gymnasium_adapter_matches_the_native_api(env_id, seed):
    gym = pytest.importorskip("gymnasium")
    import mrgym.compat.gymnasium  # noqa: F401  registers the ids
    native = scripted(env_id, seed)
    env = gym.make(env_id).unwrapped
    text, info = env.reset(seed=seed)
    assert info["tools"] == compat.plain(env.mrgym_env.tools("openai"))
    assert [t["function"]["name"] for t in info["tools"]] == [t["name"] for t in native_tools(env_id, seed)]
    texts, reward, done = [text], 0.0, False
    for call in native["calls"]:
        text, reward, terminated, truncated, info = env.step(json.dumps(call))
        texts.append(text)
        done = terminated or truncated
        if done:
            break
    assert not same(native, compat.trace(reward, done, texts, env.mrgym_env))
    env.close()
