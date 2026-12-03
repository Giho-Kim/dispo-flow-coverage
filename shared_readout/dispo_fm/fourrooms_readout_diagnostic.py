"""Evaluate planning and readout variants on a joint Four Rooms checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .core import Config, Flow, resolve_device
from .offline_data import load_replay


def replay_successors(replay, cells, actions):
    arrays = replay.arrays
    state = arrays['observations'].argmax(1)
    following = arrays['next_observations'].argmax(1)
    action = arrays['actions']
    table = np.full((cells, actions), -1, dtype=int)
    table[state, action] = following
    if (table < 0).any() or not np.array_equal(table[state, action], following):
        raise ValueError('Planning requires a complete deterministic replay transition table')
    return table


def shortest_distances(successors, goals):
    distances = np.full((len(successors), len(goals)), np.inf)
    distances[goals, np.arange(len(goals))] = 0
    for _ in range(len(successors)):
        distances = np.minimum(distances, 1 + distances[successors].min(1))
    return distances


@torch.no_grad()
def rollout(flow, readout, coords, successors, goals, rewards, weights, planner, seed, episodes,
            waypoint_tables):
    rng = torch.Generator(device=coords.device).manual_seed(seed)
    task = torch.arange(len(goals), device=coords.device).repeat_interleave(episodes)
    states = torch.zeros_like(task)
    target = goals[task]
    returns = torch.zeros_like(states, dtype=coords.dtype)
    reached = torch.zeros_like(states, dtype=torch.bool)
    horizon = 64
    gamma = flow.config.gamma
    if planner.startswith('lookahead'):
        if planner == 'lookahead-zero-8':
            values = torch.zeros_like(rewards)
        else:
            samples = flow.sample(coords.repeat_interleave(256, dim=0), rng)
            scores = samples.reshape(len(coords), 256, -1) @ weights.T
            values = scores.topk(16, dim=1).values.mean(1) if planner == 'lookahead-tail' else scores.mean(1)
        depth = int(planner.rsplit('-', 1)[1]) if planner[-1].isdigit() else 4
        for _ in range(depth - 1):
            values = rewards + gamma * values[successors].amax(1)
    for t in range(horizon):
        returns += gamma ** t * rewards[states, task]
        if planner.startswith('lookahead'):
            scores = values[successors[states], task[:, None]]
            # At a tie, favor a move while traveling and holding once at the goal.
            scores += 1e-6 * ((successors[states] != states[:, None]) & (states != target)[:, None])
            action = scores.argmax(1)
        elif planner == 'replay-shortest':
            action = weights[successors[states], task[:, None]].argmin(1)
            stay = (successors[states] == states[:, None]).int().argmax(1)
            action = torch.where(states == target, stay, action)
        else:
            obs = coords[states]
            samples = flow.sample(obs.repeat_interleave(128, dim=0), rng).reshape(len(obs), 128, -1)
            if planner.startswith('waypoint-'):
                waypoint = waypoint_tables[int(planner.rsplit('-', 1)[1])][states, task]
                task_weights = weights[waypoint]
            else:
                task_weights = weights[task]
            scores = (samples @ task_weights.unsqueeze(-1)).squeeze(-1)
            elites = 8 if planner.endswith('vote') else 1
            order = scores.topk(elites, dim=1).indices
            picked = samples.gather(1, order[..., None].expand(-1, -1, samples.size(-1)))
            context = torch.cat((obs[:, None].expand(-1, elites, -1), picked), dim=-1).flatten(0, 1)
            copies = 4 if elites > 1 else 1
            actions = readout.sample(context.repeat_interleave(copies, dim=0), rng).argmax(1)
            votes = torch.nn.functional.one_hot(actions, num_classes=successors.size(1))
            action = votes.reshape(len(obs), elites * copies, -1).sum(1).argmax(1)
        states = successors[states, action]
        reached |= states == target
    return {
        'mean_return': float(returns.mean() / sum(gamma ** t for t in range(horizon))),
        'goal_hits': reached.reshape(len(goals), episodes).sum(1).tolist(),
        'episodes_per_goal': episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--offline-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--episodes', type=int, default=16)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
    dtype = torch.float32 if device.type == 'cuda' else torch.float64
    replay = load_replay(args.offline_data, dict(environment='fourrooms', seed=0, branching=1, features='state'))
    from environments import FOURROOMS_GOALS, fourrooms_cells, fourrooms_rbf_features

    cells = fourrooms_cells()
    goal_ids = [cells.index(g) for g in FOURROOMS_GOALS]
    successors_np = replay_successors(replay, len(cells), 4)
    distances = shortest_distances(successors_np, goal_ids)
    goal_values = fourrooms_rbf_features()[:, goal_ids]
    shaped = np.exp(-distances / 6)
    torchdata = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    successors = torch.as_tensor(successors_np, device=device)
    goals = torch.as_tensor(goal_ids, device=device)
    rewards = torchdata(goal_values)
    waypoint_tables = {}
    next_on_route = np.take_along_axis(successors_np[:, :, None], distances[successors_np].argmin(1)[:, None, :], 1)[:, 0]
    next_on_route[goal_ids, np.arange(len(goal_ids))] = goal_ids
    for hops in (2, 4, 8):
        waypoint = np.broadcast_to(np.arange(len(cells))[:, None], next_on_route.shape)
        for _ in range(hops):
            waypoint = next_on_route[waypoint, np.arange(len(goal_ids))]
        waypoint_tables[hops] = torch.as_tensor(waypoint, device=device)
    results = []
    for path in args.checkpoint:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        features = torch.load(path.parent / 'features.pt', map_location='cpu', weights_only=False)
        phi = features['features'].astype(np.float64)
        coords = torchdata(features['coordinates'])
        config = Config(**ckpt['config'])
        scale = 1 - config.gamma
        init = torch.Generator().manual_seed(config.seed)
        flow = Flow(config.feature_dim, config.obs_dim, config, init, device, dtype,
                    np.asarray(config.feature_low) / scale, np.asarray(config.feature_high) / scale, outcome=True)
        readout = Flow(4, config.obs_dim + config.feature_dim, config, init, device, dtype)
        flow.ema.load_state_dict(ckpt['ema'])
        readout.ema.load_state_dict(ckpt['readout']['ema'])
        fitted = torchdata(np.linalg.lstsq(phi, goal_values, rcond=1e-4)[0].T)
        geodesic = torchdata(np.linalg.lstsq(phi, shaped, rcond=1e-4)[0].T)
        xy = features['coordinates']
        nearby = np.exp(-np.square(xy[:, None] - xy[None, :]).sum(2) / 8)
        waypoint_weights = torchdata(np.linalg.lstsq(phi, nearby, rcond=1e-4)[0].T)
        for planner, weights in (
            ('top1', fitted), ('elite-vote', fitted), ('geodesic-top1', geodesic),
            ('geodesic-vote', geodesic), ('lookahead-mean', fitted), ('lookahead-tail', fitted),
            ('lookahead-mean-1', fitted), ('lookahead-mean-8', fitted),
            ('lookahead-zero-8', fitted),
            ('waypoint-2', waypoint_weights), ('waypoint-4', waypoint_weights),
            ('waypoint-8', waypoint_weights),
            ('replay-shortest', torchdata(distances)),
        ):
            metrics = rollout(flow, readout, coords, successors, goals, rewards, weights, planner,
                              93282, args.episodes, waypoint_tables)
            row = dict(updates=ckpt['updates'], planner=planner, **metrics)
            print(json.dumps(row), flush=True)
            results.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
