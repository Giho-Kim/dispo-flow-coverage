"""Train DiSPO-FM on Four Rooms coordinates, with an optional readout."""

import argparse
from dataclasses import asdict, replace
from copy import copy, deepcopy
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .core import Config, Flow, bellman_target, resolve_device
from .features import fourier_features, make_fourier_kernels
from .offline_data import load_replay, make_discrete_experiment


class CategoricalReadout:
    def __init__(self, actions, context_dim, config, device, dtype):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed + 1)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(context_dim, 256), torch.nn.GELU(),
                torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, actions),
            ).to(device=device, dtype=dtype)
        self.ema = deepcopy(self.net).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.lr, fused=device.type == 'cuda')
        self.config = config
        self.steps = 0

    def loss(self, context, actions, _rng):
        return torch.nn.functional.cross_entropy(self.net(context), actions.argmax(1))

    def backward(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

    def step(self):
        self.optimizer.step()
        self.steps += 1

    @torch.no_grad()
    def update_ema(self):
        torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), self.config.tau)

    @torch.no_grad()
    def sample(self, context, rng):
        probabilities = self.ema(context).softmax(1)
        actions = torch.multinomial(probabilities, 1, generator=rng).squeeze(1)
        return torch.nn.functional.one_hot(actions, num_classes=probabilities.shape[1])


@torch.no_grad()
def evaluate(flow, coordinates, exact, draws, seed):
    rng = torch.Generator(device=coordinates.device).manual_seed(seed)
    samples = flow.sample(coordinates.repeat_interleave(draws, dim=0), rng)
    mean = (1 - flow.config.gamma) * samples.reshape(len(coordinates), draws, -1).mean(dim=1)
    mean = mean.cpu().numpy()
    # Exclude the constant feature from the spatial prediction metric.
    error = mean[:, :-1] - exact[:, :-1]
    centered = exact[:, :-1] - exact[:, :-1].mean(axis=0)
    return {
        'updates': flow.steps,
        'outcome_mean_rmse': float(np.sqrt(np.mean(error ** 2))),
        'outcome_constant_baseline_rmse': float(np.sqrt(np.mean(centered ** 2))),
        'constant_feature_rmse': float(np.sqrt(np.mean((mean[:, -1] - exact[:, -1]) ** 2))),
    }


@torch.no_grad()
def evaluate_readout(flow, readout, coordinates, successors, goal_ids, rewards, weights, *, seed,
                     candidates, elites, normalize_readout, guidance_strength=None, action_draws=1):
    rng = torch.Generator(device=coordinates.device).manual_seed(seed)
    episodes_per_goal, horizon = 16, 64
    task_ids = torch.arange(len(goal_ids), device=coordinates.device).repeat_interleave(episodes_per_goal)
    states = torch.zeros_like(task_ids)
    goal = goal_ids[task_ids]
    task_weights = weights[task_ids]
    returns = torch.zeros_like(states, dtype=coordinates.dtype)
    reached = torch.zeros_like(states, dtype=torch.bool)
    if guidance_strength is not None:
        guidance = task_weights * (.5 * (1 - flow.config.gamma) * guidance_strength) * flow.span
    visits_scale = sum(flow.config.gamma ** t for t in range(horizon))
    for t in range(horizon):
        returns += flow.config.gamma ** t * rewards[states, task_ids]
        obs = coordinates[states]
        if guidance_strength is not None:
            outcomes = flow.sample(obs, rng, guidance=guidance, guidance_method='cov-g')
        else:
            outcome_batches = []
            batch_size = max(1, 8192 // candidates)
            for batch_obs, batch_weights in zip(obs.split(batch_size), task_weights.split(batch_size)):
                samples = flow.sample(batch_obs.repeat_interleave(candidates, dim=0), rng)
                bank = samples.reshape(len(batch_obs), candidates, -1)
                scores = (bank @ batch_weights.unsqueeze(-1)).squeeze(-1)
                if elites == 1:
                    best = scores.argmax(1, keepdim=True)
                else:
                    best = scores.topk(elites, dim=1).indices
                outcome_batches.append(bank.gather(1, best[..., None].expand(-1, -1, bank.shape[-1])).mean(1))
            outcomes = torch.cat(outcome_batches)
        context = readout_context(obs, outcomes, flow.config.gamma, normalize_readout)
        sampled = readout.sample(context.repeat_interleave(action_draws, dim=0), rng).argmax(1)
        if action_draws == 1:
            actions = sampled
        else:
            votes = torch.nn.functional.one_hot(sampled, num_classes=successors.shape[1])
            actions = votes.reshape(len(context), action_draws, -1).sum(1).argmax(1)
        states = successors[states, actions]
        reached |= states == goal
    rates = reached.reshape(len(goal_ids), episodes_per_goal).float().mean(1)
    return {
        'readout_updates': readout.steps,
        'mean_return': float(returns.mean() / visits_scale),
        'corner_hit_rate': float(rates.mean()),
        'corner_hit_rates': rates.tolist(),
    }


def readout_context(obs, outcome, gamma, normalize):
    if normalize:
        return torch.cat((obs / 10, (1 - gamma) * outcome), dim=1)
    return torch.cat((obs, outcome), dim=1)


def bellman_flow_loss(flow, current, following, features, rng, objective):
    """Vector-valued, behavior-policy TD at a random flow time."""
    c = flow.config
    t = torch.rand((len(current), 1), device=current.device, dtype=current.dtype, generator=rng)
    noise = torch.randn(features.shape, device=current.device, dtype=current.dtype, generator=rng)
    gamma = c.gamma
    # If normalized(m) = A*m+b, normalized(phi+gamma*m) = A*phi+(1-gamma)*b+gamma*normalized(m).
    shift = 2 * features / flow.span - (1 - gamma) * (2 * flow.lower / flow.span + 1)
    with torch.no_grad():
        embedding = flow.ema.context_embedding(following)
        dt = t / c.ode_steps
        sample = noise
        for step in range(c.ode_steps):
            time_embedding = flow.ema.time_embedding(step * dt)
            sample = sample + dt * flow.ema.velocity(sample, time_embedding, embedding)
        next_velocity = flow.ema.velocity(sample, flow.ema.time_embedding(t), embedding)
        if objective == 'value-forcing':
            extra = torch.randn(features.shape, device=current.device, dtype=current.dtype, generator=rng)
            extra = (1 - gamma ** 2) ** .5 * extra
            point = t * shift + gamma * sample + (1 - t) * extra
            velocity = shift + gamma * next_velocity - extra
        else:
            # Value Flows DCFM, paired with the existing endpoint loss.
            point = shift + gamma * sample
            velocity = next_velocity
    prediction = flow.net(point, t, current)
    return (prediction - velocity).square().mean()



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument('--joint', action='store_true', help='Train both models from scratch')
    initial.add_argument('--resume', type=Path, help='Resume from the latest checkpoint in --output')
    initial.add_argument('--init-readout-from', type=Path,
                         help='Start a new joint run from an outcome-only checkpoint')
    initial.add_argument('--evaluate-checkpoint', type=Path, help='Evaluate a saved joint checkpoint')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--backbone', choices=('unet', 'fql-mlp'),
                        help='New runs default to U-Net. FQL MLP uses fixed-rate Adam and endpoint clipping.')
    parser.add_argument('--dispo-outcome', action='store_true',
                        help='New runs: dataset feature bounds and per-step clean endpoint clipping')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--updates', type=int, help='Total update target, including completed updates')
    parser.add_argument('--eval-every', type=int, default=1280, help='Evaluation and checkpoint interval in updates')
    parser.add_argument('--eval-draws', type=int, default=64, help='Outcome samples per starting cell')
    parser.add_argument('--gamma', type=float)
    parser.add_argument('--outcome-objective', choices=('endpoint', 'value-forcing', 'value-flows'))
    parser.add_argument('--feature-map', choices=('fourier', 'rbf'))
    parser.add_argument('--categorical-readout', action='store_true', help='Use categorical likelihood for discrete actions')
    parser.add_argument('--moving-only-data', action='store_true', help='Discard wall collisions from offline training')
    parser.add_argument('--bootstrap-steps', type=int, help='Consecutive offline transitions per FM target')
    parser.add_argument('--eval-candidates', type=int, default=128)
    parser.add_argument('--eval-seed', type=int, default=93282)
    parser.add_argument('--eval-elites', type=int, default=1)
    parser.add_argument('--eval-guidance', type=float, help='Use endpoint-guided FM instead of random shooting')
    parser.add_argument('--eval-action-draws', type=int, default=1)
    parser.add_argument('--ode-steps', type=int, help='Euler steps for a new training run')
    parser.add_argument('--eval-ode-steps', type=int)
    args = parser.parse_args()
    source = args.resume or args.init_readout_from or args.evaluate_checkpoint
    if args.ode_steps is not None and (args.ode_steps < 1 or source):
        parser.error('--ode-steps must be positive and applies to fresh runs')
    if args.eval_ode_steps is not None and args.eval_ode_steps < 1:
        parser.error('--eval-ode-steps must be positive')
    if args.eval_action_draws < 1:
        parser.error('--eval-action-draws must be positive')
    if args.eval_guidance is not None and (not np.isfinite(args.eval_guidance) or args.eval_guidance < 0):
        parser.error('--eval-guidance must be finite and nonnegative')
    if args.gamma is not None and (not 0 < args.gamma < 1 or source):
        parser.error('--gamma must be between 0 and 1 and is only configurable for fresh runs')
    if not 1 <= args.eval_elites <= args.eval_candidates:
        parser.error('--eval-elites must be between 1 and --eval-candidates')
    if min(v for v in (args.batch_size, args.updates, args.eval_every, args.eval_draws) if v is not None) < 1:
        parser.error('Batch size, updates, evaluation interval and draws must be positive')
    if args.bootstrap_steps is not None and (args.bootstrap_steps < 1 or source):
        parser.error('--bootstrap-steps must be positive and applies to new runs')
    if args.categorical_readout and not args.joint:
        parser.error('--categorical-readout requires a fresh --joint run')
    if source and args.moving_only_data:
        parser.error('--moving-only-data applies to new runs')
    if source and args.outcome_objective is not None:
        parser.error('--outcome-objective applies to new runs')
    if source and args.feature_map is not None:
        parser.error('--feature-map applies to new runs; checkpoints restore their feature map')
    if source and args.dispo_outcome:
        parser.error('--dispo-outcome applies to new runs; resume restores the checkpoint settings')

    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
    dtype = torch.float32 if device.type == 'cuda' else torch.float64
    args.output.mkdir(parents=True, exist_ok=bool(args.resume or args.evaluate_checkpoint))
    if not args.evaluate_checkpoint:
        lock = (args.output / 'run.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another outcome run is using this output directory')

    with args.offline_data.open('rb') as stream:
        dataset_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    spec = dict(environment='fourrooms', seed=0, branching=1, features='state')
    replay = load_replay(args.offline_data, spec)
    from environments import fourrooms_cells, fourrooms_rbf_features

    checkpoint = None
    if args.resume:
        latest = max(args.output.glob('outcome_*.pt'),
                     key=lambda path: int(path.stem.rsplit('_', 1)[1]), default=None)
        if latest is None or latest.resolve() != args.resume.resolve():
            parser.error('--resume must point to the latest outcome checkpoint in --output')
    if source:
        checkpoint = torch.load(source, map_location='cpu', weights_only=True)
        if args.init_readout_from and 'readout' in checkpoint:
            parser.error('--init-readout-from requires an outcome-only checkpoint')
        saved = Config(**checkpoint['config'])
        if args.backbone is not None and args.backbone != saved.flow_backbone:
            parser.error('Resume requires the checkpoint backbone')
        if checkpoint.get('dataset_hash', dataset_hash) != dataset_hash:
            parser.error('Resume requires the original offline dataset')
        if checkpoint.get('device_type', device.type) != device.type:
            parser.error('Resume requires the same device type (CPU or CUDA)')
        if (args.seed is not None and args.seed != saved.seed or
                args.batch_size is not None and args.batch_size != saved.batch_size):
            parser.error('Resume preserves the checkpoint seed and batch size')
        config = replace(saved, total_updates=args.updates or saved.total_updates)
        if args.evaluate_checkpoint and 'readout' not in checkpoint:
            parser.error('--evaluate-checkpoint requires a joint checkpoint')
        if not args.evaluate_checkpoint and config.total_updates <= checkpoint['updates']:
            parser.error('--updates must exceed the checkpoint update count')
    else:
        fql = args.backbone == 'fql-mlp'
        feature_dim = len(fourrooms_cells()) + 1 if args.feature_map == 'rbf' else 129
        config = Config(obs_dim=2, feature_dim=feature_dim, seed=args.seed or 0,
                        gamma=args.gamma if args.gamma is not None else .99,
                        batch_size=args.batch_size or 256, total_updates=args.updates or 12800,
                        flow_backbone=args.backbone or 'unet',
                        fql_optimizer=fql, outcome_step_clip=not fql, ode_steps=args.ode_steps or 10)
    # The simulator indexes cells as (row, column). The model uses (x, y).
    coords_np = np.asarray(fourrooms_cells(), dtype=np.float32)[:, ::-1].copy()
    if checkpoint is None:
        kernels = None
        if args.feature_map == 'rbf':
            phi = np.column_stack((fourrooms_rbf_features(), np.ones(len(coords_np)))).astype(np.float32)
        else:
            kernels = make_fourier_kernels(2)
            phi = fourier_features(coords_np, device, kernels)
        torch.save({'coordinates': coords_np, 'features': phi, 'fourier_kernels': kernels},
                   args.output / 'features.pt')
    else:
        # The original run saved NumPy arrays in this local feature file.
        features = torch.load(source.parent / 'features.pt', map_location='cpu', weights_only=False)
        if not np.array_equal(features['coordinates'], coords_np):
            parser.error('Checkpoint coordinates do not match the Four Rooms layout')
        phi = features['features']
        if phi.shape != (len(coords_np), config.feature_dim) or config.obs_dim != 2:
            parser.error('Checkpoint features do not match the outcome model')
        if args.init_readout_from:
            torch.save(features, args.output / 'features.pt')
    bootstrap_steps = checkpoint.get('bootstrap_steps', 1) if checkpoint else (args.bootstrap_steps or 1)
    objective = checkpoint.get('outcome_objective', 'endpoint') if checkpoint else (args.outcome_objective or 'endpoint')
    if objective != 'endpoint' and (bootstrap_steps != 1 or config.ode_solver != 'euler'):
        parser.error('Bellman flow objectives require one transition and Euler integration')
    moving_only_data = checkpoint.get('moving_only_data', False) if checkpoint else args.moving_only_data
    arrays = replay.arrays
    states = arrays['observations'].argmax(axis=1)
    successors = arrays['next_observations'].argmax(axis=1)
    actions = arrays['actions']
    if args.dispo_outcome:
        observed_features = phi[states]
        low = observed_features.min(axis=0)
        high = observed_features.max(axis=0)
        low[-1], high[-1] = 0., 1.
        if np.any(high <= low):
            parser.error('The dataset has a feature with zero range')
        config = replace(config, feature_low=tuple(map(float, low)),
                         feature_high=tuple(map(float, high)), outcome_step_clip='keep-noise')
    transition = make_discrete_experiment('fourrooms', 0, 1)['env_factory']()._p
    counts = np.bincount(states * transition.shape[1] + actions,
                         minlength=len(coords_np) * transition.shape[1]).reshape(transition.shape[:2])
    if counts.min() <= 0 or not np.all(counts == counts[:, :1]):
        parser.error('The exact reference requires every action to be equally represented at each cell')
    if not np.all(transition[states, actions, successors] == 1):
        parser.error('Offline transitions do not match the Four Rooms dynamics')
    scale = 1 - config.gamma
    eligible = successors != states if moving_only_data else np.ones(len(states), dtype=bool)
    replay_table = np.full(transition.shape[:2], len(coords_np), dtype=np.int64)
    replay_table[states[eligible], actions[eligible]] = successors[eligible]
    action_counts = (replay_table < len(coords_np)).sum(axis=1)
    if (action_counts == 0).any():
        parser.error('Offline filtering removed every action at a state')
    behavior = np.zeros((len(coords_np), len(coords_np) + 1))
    np.add.at(behavior, (np.arange(len(coords_np))[:, None], replay_table),
              1 / action_counts[:, None])
    exact = np.linalg.solve(np.eye(len(coords_np)) - config.gamma * behavior[:, :-1], scale * phi)
    coordinates = torch.as_tensor(coords_np, dtype=dtype, device=device)
    feature_table = torch.as_tensor(phi, dtype=dtype, device=device)
    start_ids = torch.as_tensor(states[eligible], device=device)
    successor_ids = torch.as_tensor(successors[eligible], device=device)
    terminated = torch.zeros(config.batch_size, dtype=dtype, device=device)
    if bootstrap_steps > 1:
        replay_table = torch.as_tensor(np.sort(replay_table, axis=1) if moving_only_data else replay_table,
                                       device=device)
        action_counts = torch.as_tensor(action_counts, device=device)
        continuation_discount = config.gamma ** bootstrap_steps
    default_low = np.r_[np.full(phi.shape[1] - 1, -1.), 0.]
    lower = np.asarray(config.feature_low if config.feature_low is not None else default_low) / scale
    upper = np.asarray(config.feature_high if config.feature_high is not None else 1.) / scale
    flow = Flow(phi.shape[1], 2, config, torch.Generator().manual_seed(config.seed),
                device, dtype, lower, upper, outcome=True)
    rng = torch.Generator(device=device).manual_seed(config.seed)
    readout = None
    categorical_readout = args.categorical_readout if checkpoint is None else checkpoint.get('categorical_readout', False)
    normalize_readout = args.joint or (checkpoint is not None and checkpoint.get('normalize_readout', False))
    if args.joint or args.init_readout_from or (checkpoint is not None and 'readout' in checkpoint):
        from environments import FOURROOMS_GOALS

        goal_indices = [fourrooms_cells().index(goal) for goal in FOURROOMS_GOALS]
        goal_values = fourrooms_rbf_features()[:, goal_indices]
        if np.array_equal(phi[:, goal_indices], goal_values.astype(phi.dtype)):
            fitted = np.eye(phi.shape[1])[:, goal_indices]
        else:
            fitted = np.linalg.lstsq(phi.astype(np.float64), goal_values, rcond=1e-4)[0]
        goal_ids = torch.as_tensor(goal_indices, device=device)
        rewards = torch.as_tensor(goal_values, dtype=dtype, device=device)
        weights = torch.as_tensor(fitted.T, dtype=dtype, device=device)
        table = torch.as_tensor(transition.argmax(2), device=device)
        action_ids = torch.as_tensor(actions[eligible], device=device)
        action_targets = 2 * torch.eye(transition.shape[1], dtype=dtype, device=device) - 1
        if categorical_readout:
            readout = CategoricalReadout(transition.shape[1], 2 + phi.shape[1], config, device, dtype)
        else:
            readout = Flow(transition.shape[1], 2 + phi.shape[1], config,
                           torch.Generator().manual_seed(config.seed + 1), device, dtype)
        if checkpoint is not None and 'readout' in checkpoint:
            saved_readout = checkpoint['readout']
            readout.net.load_state_dict(saved_readout['model'])
            readout.ema.load_state_dict(saved_readout['ema'])
            if not args.evaluate_checkpoint:
                readout.optimizer.load_state_dict(saved_readout['optimizer'])
            readout.steps = saved_readout['updates']
    if checkpoint is not None:
        flow.net.load_state_dict(checkpoint['model'])
        flow.ema.load_state_dict(checkpoint['ema'])
        if not args.evaluate_checkpoint:
            flow.optimizer.load_state_dict(checkpoint['optimizer'])
        rng.set_state(checkpoint['rng'])
        flow.steps = checkpoint['updates']
        del checkpoint
        if not args.evaluate_checkpoint:
            print(json.dumps({'event': 'resume', 'updates': flow.steps,
                              'target_updates': config.total_updates}), flush=True)

    eval_flow, eval_readout = flow, readout
    eval_steps = args.eval_ode_steps or config.ode_steps
    if eval_steps != config.ode_steps:
        eval_config = replace(config, ode_steps=eval_steps)
        eval_flow = copy(flow)
        eval_flow.config = eval_config
        if readout is not None:
            eval_readout = copy(readout)
            eval_readout.config = eval_config

    def report(loss=None, readout_loss=None):
        eval_flow.steps = flow.steps
        row = evaluate(eval_flow, coordinates, exact, args.eval_draws, seed=93281)
        row['outcome_objective'] = objective
        if loss is not None:
            row['flow_loss'] = loss
        if readout is not None:
            eval_readout.steps = readout.steps
            row.update(evaluate_readout(eval_flow, eval_readout, coordinates, table, goal_ids, rewards, weights, seed=args.eval_seed,
                                        candidates=args.eval_candidates, elites=args.eval_elites,
                                        normalize_readout=normalize_readout, guidance_strength=args.eval_guidance,
                                        action_draws=args.eval_action_draws))
        if readout_loss is not None:
            row['readout_loss'] = readout_loss
        if readout is not None:
            row['eval_seed'] = args.eval_seed
            row['action_draws'] = args.eval_action_draws
            row['ode_steps'] = eval_steps
            row['train_ode_steps'] = config.ode_steps
            if args.eval_guidance is None:
                row.update(candidates=args.eval_candidates, elites=args.eval_elites)
            else:
                row['guidance'] = args.eval_guidance
        print(json.dumps(row), flush=True)
        filename = 'metrics.jsonl'
        if args.evaluate_checkpoint:
            suffix = f'_elites_{args.eval_elites}' if args.eval_elites != 1 else ''
            if args.eval_guidance is None:
                filename = f'eval_candidates_{args.eval_candidates}{suffix}.jsonl'
            else:
                filename = f'eval_guidance_{args.eval_guidance:g}.jsonl'
            if args.eval_ode_steps is not None:
                filename = f'{Path(filename).stem}_ode_steps_{args.eval_ode_steps}.jsonl'
            if args.eval_action_draws > 1:
                filename = f'{Path(filename).stem}_action_draws_{args.eval_action_draws}.jsonl'
        with (args.output / filename).open('a') as stream:
            stream.write(json.dumps(row) + '\n')

    if args.resume is None:
        report()
    if args.evaluate_checkpoint:
        return
    loss_sum = torch.zeros((), device=device, dtype=dtype)
    readout_sum = torch.zeros_like(loss_sum)
    interval = 0
    for _ in tqdm(range(flow.steps, config.total_updates), initial=flow.steps,
                  total=config.total_updates, unit='update', desc='Four Rooms outcome'):
        ids = torch.randint(len(start_ids), (config.batch_size,), device=device, generator=rng)
        current, following = start_ids[ids], successor_ids[ids]
        if bootstrap_steps == 1:
            next_outcomes = flow.sample(coordinates[following], rng)
            target = bellman_target(feature_table[current], next_outcomes, terminated, config.gamma)
        else:
            prefix = feature_table[current]
            for step in range(1, bootstrap_steps):
                prefix = prefix.add(feature_table[following], alpha=config.gamma ** step)
                if moving_only_data:
                    draw = torch.rand(following.shape, device=device, generator=rng)
                    next_action = (draw * action_counts[following]).long()
                else:
                    next_action = torch.randint(replay_table.shape[1], following.shape, device=device, generator=rng)
                following = replay_table[following, next_action]
            next_outcomes = flow.sample(coordinates[following], rng)
            target = prefix.add(next_outcomes, alpha=continuation_discount)
        if objective == 'value-forcing':
            loss = bellman_flow_loss(flow, coordinates[current], coordinates[following],
                                     feature_table[current], rng, objective)
        else:
            loss = flow.loss(coordinates[current], target, rng)
            if objective == 'value-flows':
                loss = loss + bellman_flow_loss(flow, coordinates[current], coordinates[following],
                                                feature_table[current], rng, objective)
        flow.backward(loss)
        flow.step()
        flow.update_ema()
        loss_sum += loss.detach()
        if readout is not None:
            context = readout_context(coordinates[current], target, config.gamma, normalize_readout)
            loss = readout.loss(context, action_targets[action_ids[ids]], rng)
            readout.backward(loss)
            readout.step()
            readout.update_ema()
            readout_sum += loss.detach()
        interval += 1
        if flow.steps % args.eval_every == 0 or flow.steps == config.total_updates:
            path = args.output / f'outcome_{flow.steps:06d}.pt'
            temporary = path.with_suffix('.tmp')
            state = {'config': asdict(config), 'updates': flow.steps,
                     'model': flow.net.state_dict(), 'ema': flow.ema.state_dict(),
                     'optimizer': flow.optimizer.state_dict(), 'rng': rng.get_state(),
                     'dataset_hash': dataset_hash, 'device_type': device.type, 'bootstrap_steps': bootstrap_steps,
                     'moving_only_data': moving_only_data, 'outcome_objective': objective}
            if readout is not None:
                state['normalize_readout'] = normalize_readout
                state['categorical_readout'] = categorical_readout
                state['readout'] = {'model': readout.net.state_dict(), 'ema': readout.ema.state_dict(),
                                    'optimizer': readout.optimizer.state_dict(), 'updates': readout.steps}
            torch.save(state, temporary)
            temporary.replace(path)
            report(float(loss_sum / interval), float(readout_sum / interval) if readout is not None else None)
            loss_sum.zero_()
            readout_sum.zero_()
            interval = 0


if __name__ == '__main__':
    main()
