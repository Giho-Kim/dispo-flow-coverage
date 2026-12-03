"""Connect the original DiSPO learner to the local Four Rooms benchmark."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
from tqdm import trange

from models.nets import RandMLP
from train import build_models, update

ROOT = Path(__file__).resolve().parents[1]


def load_data(path, seed, feature_dim):
    sys.path.insert(0, str(ROOT / 'shared_readout'))
    from environments import FOURROOMS_GOALS, fourrooms_cells, fourrooms_rbf_features, fourrooms_transitions

    cells = fourrooms_cells()
    coords = np.array(cells, dtype=np.float32)[:, ::-1].copy()
    goals = [cells.index(goal) for goal in FOURROOMS_GOALS]
    transitions = fourrooms_transitions().argmax(2)
    rewards = fourrooms_rbf_features()[:, goals].astype(np.float32)
    network = RandMLP(feature_dim // 2)
    params = network.init(jax.random.PRNGKey(seed), jnp.zeros((1, 2)))
    phases = np.asarray(network.apply(params, coords))
    features = np.c_[np.sin(phases), np.cos(phases), np.ones(len(cells), dtype=np.float32)]
    with np.load(path, allow_pickle=False) as replay:
        states = replay['replay/observations'].argmax(1)
        actions = replay['replay/actions']
        next_states = replay['replay/next_observations'].argmax(1)
        if replay['replay/terminated'].any() or not np.array_equal(transitions[states, actions], next_states):
            raise ValueError('Expected nonterminating replay matching Four Rooms transitions')
    action_vectors = 2 * np.eye(4, dtype=np.float32) - 1
    data = dict(observations=coords[states], actions=action_vectors[actions],
                next_observations=coords[next_states], features=features[states])
    rng = np.random.default_rng(seed)
    labels = next_states[rng.permutation(len(states))[:10000]]
    weights = np.linalg.lstsq(features[labels], rewards[labels], rcond=None)[0].T
    lower, upper = data['features'].min(0), data['features'].max(0)
    lower[-1], upper[-1] = 0, 1
    if (upper <= lower).any():
        raise ValueError('Every original DiSPO feature must have a positive range')
    dataset = SimpleNamespace(feature_min=lower, feature_max=upper,
                              infer_reward_weights=lambda _: weights[0, :, None])
    env = SimpleNamespace(observation_space=SimpleNamespace(shape=(2,), sample=lambda: coords[0]),
                          action_space=SimpleNamespace(shape=(4,), sample=lambda: action_vectors[0]),
                          feat_dim=features.shape[1])
    return env, dataset, data, coords, transitions, goals, rewards, weights


def make_evaluator(planner, psi_sampler, policy_sampler, weights, episodes):
    @jax.jit
    def actions(rng, psi, policy, w, observations, tasks):
        keys = jax.random.split(rng, len(observations))

        def sample(key, observation, task):
            task_weights = w.replace(params={'kernel': weights[task, :, None]})
            _, action, _ = planner(key, psi, psi_sampler, policy, policy_sampler,
                                   task_weights, observation[None])
            return action[0].argmax()

        return jax.lax.map(lambda args: sample(*args), (keys, observations, tasks), batch_size=4)

    def evaluate(psi, policy, w, coords, transitions, goals, rewards, gamma):
        rng = jax.random.PRNGKey(93282)
        tasks = np.repeat(np.arange(len(goals)), episodes)
        states = np.zeros_like(tasks)
        reached = np.zeros_like(tasks, dtype=bool)
        returns = np.zeros_like(tasks, dtype=float)
        for step in range(64):
            returns += gamma ** step * rewards[states, tasks]
            rng, key = jax.random.split(rng)
            action = np.asarray(actions(key, psi, policy, w, coords[states], tasks))
            states = transitions[states, action]
            reached |= states == np.asarray(goals)[tasks]
        hits = reached.reshape(len(goals), episodes).sum(1).tolist()
        return dict(goal_hits=hits, episodes_per_goal=episodes, success=float(reached.mean()),
                    mean_return=float(returns.mean() / sum(gamma ** t for t in range(64))))

    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline-data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--updates', type=int, default=100000)
    parser.add_argument('--eval-every', type=int, default=5000)
    parser.add_argument('--episodes', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.updates, args.eval_every, args.episodes) < 1:
        parser.error('Updates, evaluation interval and episodes must be positive')

    cfg = OmegaConf.load(ROOT / 'dispo_official/configs/dispo.yaml')
    env, dataset, data, coords, transitions, goals, rewards, weights = load_data(
        args.offline_data, cfg.seed, cfg.feat.dim)
    psi, psi_sampler, psi_loss, policy, policy_sampler, policy_loss, w, planner, rng = build_models(
        cfg, env, dataset, jax.random.PRNGKey(cfg.seed))
    evaluate = make_evaluator(planner, psi_sampler, policy_sampler, jnp.asarray(weights), args.episodes)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    path = args.output / 'latest.msgpack'
    state = dict(psi=psi, policy=policy, rng=rng, step=0)
    if args.resume:
        state = serialization.from_bytes(state, path.read_bytes())
    print(json.dumps(dict(event='start', device=str(jax.devices()[0]), updates=state['step'],
                          target=args.updates, batch_size=cfg.training.batch_size,
                          ddim_steps=cfg.sampling.n_inference_steps)), flush=True)
    n = len(data['actions'])
    batch_size = cfg.training.batch_size
    per_epoch = n // batch_size
    if per_epoch == 0:
        parser.error('Replay is smaller than the original DiSPO batch')
    first_step = state['step'] + 1
    for step in trange(first_step, args.updates + 1, desc='Original DiSPO', mininterval=2):
        epoch, batch = divmod(step - 1, per_epoch)
        if batch == 0 or step == first_step:
            ids = np.random.default_rng(np.random.SeedSequence([cfg.seed, epoch])).permutation(n)
        idx = ids[batch * batch_size:(batch + 1) * batch_size]
        rng, psi, policy, losses = update(cfg, state['rng'], state['psi'], psi_sampler, psi_loss,
                                          state['policy'], policy_loss, {k: jnp.asarray(v[idx]) for k, v in data.items()})
        state = dict(psi=psi, policy=policy, rng=rng, step=step)
        if step % args.eval_every and step != args.updates:
            continue
        row = dict(updates=step, **{key: float(value) for key, value in losses.items()})
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(serialization.to_bytes(state))
        temporary.replace(path)
        row.update(evaluate(psi, policy, w, coords, transitions, goals, rewards, cfg.gamma))
        print(json.dumps(row), flush=True)
        with (args.output / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
