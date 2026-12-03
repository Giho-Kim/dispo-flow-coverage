"""Distill replay-based navigation into a readout for a fixed outcome checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .core import Config, Flow, resolve_device
from .fourrooms_readout_diagnostic import replay_successors, shortest_distances
from .offline_data import load_replay


@torch.no_grad()
def select_outcomes(flow, observation, weights, rng):
    batch = len(observation)
    candidates = 128
    outcomes = flow.sample(observation.repeat_interleave(candidates, dim=0), rng)
    outcomes = outcomes.reshape(batch, candidates, -1)
    best = (outcomes @ weights.unsqueeze(-1)).squeeze(-1).argmax(dim=1)
    return outcomes[torch.arange(batch, device=observation.device), best]


def inputs(coords, goals, outcome, gamma, goal_conditioned):
    features = [coords / 10, (1 - gamma) * outcome]
    if goal_conditioned:
        features.append(goals / 10)
    return torch.cat(features, dim=1)


@torch.no_grad()
def evaluate(flow, policy, coords, next_state, goal_ids, weights, reward, goal_conditioned, seed):
    device = coords.device
    rng = torch.Generator(device=device).manual_seed(seed)
    episodes = 16
    task = torch.arange(len(goal_ids), device=device).repeat_interleave(episodes)
    state = torch.zeros_like(task)
    destination = goal_ids[task]
    reached = state == destination
    returns = torch.zeros(len(task), device=device)
    gamma = flow.config.gamma
    horizon = 64
    for step in range(horizon):
        returns += gamma ** step * reward[state, task]
        outcome = select_outcomes(flow, coords[state], weights[task], rng)
        context = inputs(coords[state], coords[destination], outcome, gamma, goal_conditioned)
        action = policy(context).argmax(1)
        state = next_state[state, action]
        reached |= state == destination
    return {
        'goal_hits': reached.reshape(len(goal_ids), episodes).sum(1).tolist(),
        'episodes_per_goal': episodes,
        'mean_return': float(returns.mean() / sum(gamma ** t for t in range(horizon))),
    }


def make_policy(input_dim, device):
    return nn.Sequential(nn.Linear(input_dim, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                         nn.Linear(256, 4)).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--offline-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--verify-readout', type=Path)
    parser.add_argument('--verification-seed', type=int, default=47731)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
    torch.manual_seed(0)
    replay = load_replay(args.offline_data, dict(environment='fourrooms', seed=0, branching=1, features='state'))
    from shared_readout.environments import FOURROOMS_GOALS, fourrooms_cells, fourrooms_rbf_features

    cells = fourrooms_cells()
    ids = [cells.index(g) for g in FOURROOMS_GOALS]
    successors = replay_successors(replay, len(cells), 4)
    distance = shortest_distances(successors, ids)
    action_distances = distance[successors]
    admissible = action_distances == action_distances.min(axis=1, keepdims=True)
    # At the goal, staying gives the full remaining reward.
    admissible[ids, :, np.arange(len(ids))] = successors[ids] == np.asarray(ids)[:, None]

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = Config(**ckpt['config'])
    features = torch.load(args.checkpoint.parent / 'features.pt', map_location='cpu', weights_only=False)
    coords = torch.as_tensor(features['coordinates'], device=device)
    phi = features['features'].astype(np.float64)
    scale = 1 - cfg.gamma
    flow = Flow(cfg.feature_dim, cfg.obs_dim, cfg, torch.Generator().manual_seed(0), device, coords.dtype,
                np.asarray(cfg.feature_low) / scale, np.asarray(cfg.feature_high) / scale, outcome=True)
    flow.ema.load_state_dict(ckpt['ema'])
    goal_values = fourrooms_rbf_features()[:, ids]
    weights = torch.as_tensor(np.linalg.lstsq(phi, goal_values, rcond=1e-4)[0].T, device=device, dtype=coords.dtype)
    rewards = torch.as_tensor(goal_values, device=device, dtype=coords.dtype)
    goal_ids = torch.as_tensor(ids, device=device)
    next_state = torch.as_tensor(successors, device=device)
    if args.verify_readout:
        saved = torch.load(args.verify_readout, map_location=device, weights_only=True)
        if Path(saved['outcome_checkpoint']) != args.checkpoint.resolve():
            parser.error('--checkpoint must match the outcome checkpoint used to train the readout')
        conditioned = saved['goal_conditioned']
        policy = make_policy(2 + cfg.feature_dim + 2 * conditioned, device)
        policy.load_state_dict(saved['model'])
        metrics = evaluate(flow, policy, coords, next_state, goal_ids, weights, rewards, conditioned,
                           args.verification_seed)
        row = dict(readout=args.verify_readout.stem, steps=saved['steps'], flow_updates=ckpt['updates'],
                   verification_seed=args.verification_seed, **metrics)
        print(json.dumps(row), flush=True)
        with (args.output / 'metrics.jsonl').open('a') as output:
            output.write(json.dumps(row) + '\n')
        return

    rng = torch.Generator(device=device).manual_seed(281)
    states = torch.arange(len(cells), device=device).repeat_interleave(len(ids))
    tasks = torch.arange(len(ids), device=device).repeat(len(cells))
    state_coords, goal_coords = coords[states], coords[goal_ids[tasks]]
    with torch.no_grad():
        bank = torch.cat([select_outcomes(flow, state_coords, weights[tasks], rng) for _ in range(24)])
    states = states.repeat(24)
    tasks = tasks.repeat(24)
    legal = torch.as_tensor(admissible, device=device)[states, :, tasks]

    args.output.mkdir(parents=True, exist_ok=False)
    for goal_conditioned in (False, True):
        name = 'goal-conditioned' if goal_conditioned else 'outcome-only'
        x = inputs(coords[states], coords[goal_ids[tasks]], bank, cfg.gamma, goal_conditioned)
        policy = make_policy(x.shape[1], device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        for step in range(1, args.steps + 1):
            batch = torch.randint(len(x), (256,), generator=rng, device=device)
            logits = policy(x[batch])
            # Assign probability to any action along a shortest path.
            allowed_logits = logits.masked_fill(~legal[batch], -torch.inf)
            loss = (logits.logsumexp(1) - allowed_logits.logsumexp(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 1000 and step != args.steps:
                continue
            metrics = evaluate(flow, policy, coords, next_state, goal_ids, weights, rewards, goal_conditioned, 93282)
            row = dict(readout=name, steps=step, flow_updates=ckpt['updates'], **metrics)
            print(json.dumps(row), flush=True)
            with (args.output / 'metrics.jsonl').open('a') as output:
                output.write(json.dumps(row) + '\n')
            if all(n == metrics['episodes_per_goal'] for n in metrics['goal_hits']) or step == args.steps:
                torch.save({'model': policy.state_dict(), 'goal_conditioned': goal_conditioned,
                            'outcome_checkpoint': str(args.checkpoint.resolve()), 'steps': step},
                           args.output / f'{name}.pt')
                break


if __name__ == '__main__':
    main()
