"""Offline DiSPO training and goal evaluation for OGBench mazes."""

from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np
import torch

from .core import Replay
from .features import fourier_features, make_fourier_kernels


DATASETS = tuple(f'antmaze-medium-{kind}-v0' for kind in ('navigate', 'stitch', 'explore'))
DATASETS += ('pointmaze-large-navigate-v0',)
TRAIN_UPDATES = 100_000
EVAL_UPDATES = 5_000
EVAL_EPISODES = 250


def open_env(dataset, terminate_at_goal=False):
    import ogbench
    from ogbench.locomaze import maze

    # OGBench 1.2.2 discards mkstemp's open descriptor. Track files during
    # construction and release them after MuJoCo has loaded the XML.
    temporary_files = []
    original_tempfile = maze.tempfile

    def tracked_mkstemp(*args, **kwargs):
        descriptor, path = original_tempfile.mkstemp(*args, **kwargs)
        temporary_files.append((descriptor, path))
        return descriptor, path

    maze.tempfile = SimpleNamespace(mkstemp=tracked_mkstemp)
    try:
        return ogbench.make_env_and_datasets(
            dataset, env_only=True, terminate_at_goal=terminate_at_goal)
    finally:
        maze.tempfile = original_tempfile
        for descriptor, path in temporary_files:
            os.close(descriptor)
            Path(path).unlink(missing_ok=True)


def load_replay(dataset, device, kernels=None):
    from ogbench.utils import DEFAULT_DATASET_DIR, download_datasets, load_dataset

    download_datasets([dataset])
    data = load_dataset(Path(DEFAULT_DATASET_DIR).expanduser() / f'{dataset}.npz')
    observations = data['observations']
    replay = Replay()
    replay.size = replay.capacity = len(observations)
    replay.arrays = dict(
        observations=observations, actions=data['actions'],
        features=fourier_features(observations, device, kernels),
        next_observations=data['next_observations'],
        terminated=np.zeros(replay.size, dtype=bool), truncated=data['terminals'].astype(bool),
    )
    return replay


def configure_fourier_kernels(learner, path=None):
    if learner.fourier_kernels is not None and path is None:
        return
    if path is None:
        kernels = make_fourier_kernels(learner.config.obs_dim)
    else:
        with np.load(path, allow_pickle=False) as archive:
            kernels = tuple(archive[key] for key in ('first', 'second', 'last'))
    replay = learner.replay.arrays
    ids = np.linspace(0, learner.replay.size - 1, min(1024, learner.replay.size), dtype=int)
    reconstructed = fourier_features(replay['observations'][ids], learner.device, kernels)
    error = np.sqrt(np.mean((reconstructed - replay['features'][ids]) ** 2))
    if not np.isfinite(error) or error > .005:
        raise ValueError(f'Fourier features differ from this checkpoint (RMS {error:.4g}); '
                         'supply its original kernels with --fourier-kernels')
    learner.fourier_kernels = kernels


def epoch_batches(size, batch_size, seed, start=0):
    """One seeded shuffle per epoch; skip the tail and restore the batch cursor."""
    steps = size // batch_size
    if steps == 0:
        raise ValueError('Batch size exceeds the training dataset')
    epoch, offset = divmod(start, steps)
    while True:
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        permutation = rng.permutation(size)
        for batch in range(offset, steps):
            yield permutation[batch * batch_size:(batch + 1) * batch_size]
        epoch += 1
        offset = 0


@torch.no_grad()
def evaluate_antmaze(learner, spec, episodes, seed, candidates=None):
    """Official task resets and success termination, with batched FM inference."""
    from tqdm import tqdm

    rng = torch.Generator(device=learner.device).manual_seed(seed)
    planner = spec.get('ogbench_planner', 'cov-g')
    if candidates is not None and candidates < 1:
        raise ValueError('Expected at least one OGBench candidate')
    if planner in ('legacy-guidance', 'cov-g'):
        candidates = 1
    elif candidates is None:
        candidates = spec.get('ogbench_eval_candidates', 128)
    outcome_clip = spec.get('ogbench_eval_outcome_clip', 'legacy' if planner in ('legacy-guidance', 'cov-g') else 'keep-noise')
    readout_clip = spec.get('ogbench_eval_readout_clip', 'keep-noise')
    guidance_strength = spec.get('ogbench_guidance_strength', .5)
    returns = np.zeros(episodes)
    dense_returns = np.zeros(episodes)
    successes = np.zeros(episodes, dtype=bool)
    lengths = np.zeros(episodes, dtype=np.int32)
    goal_ids = 1 + np.arange(episodes) % 5
    horizon = spec['episode_steps']
    indices = np.random.default_rng(seed).choice(
        learner.replay.size, min(10_000, learner.replay.size), replace=False)
    next_obs = learner.replay.arrays['next_observations'][indices]
    configure_fourier_kernels(learner)
    design = fourier_features(next_obs, learner.device, learner.fourier_kernels).astype(np.float64)
    # The regression design is shared across all episode goals.
    inverse_design = np.linalg.pinv(design)
    with tqdm(total=episodes, desc='OGBench evaluation', unit='episode') as progress:
        for start in range(0, episodes, 50):
            stop = min(start + 50, episodes)
            environments, observations, goals = [], [], []
            try:
                for i in range(start, stop):
                    env = open_env(spec['ogbench_dataset'], terminate_at_goal=True)
                    environments.append(env)
                    # OGBench also uses NumPy's global RNG for reset XY jitter.
                    state = np.random.get_state()
                    try:
                        np.random.seed((seed + i) % (2**32))
                        env.action_space.seed(seed + i)
                        obs, _ = env.reset(seed=seed + i, options={'task_id': int(goal_ids[i])})
                    finally:
                        np.random.set_state(state)
                    observations.append(obs)
                    goals.append(env.unwrapped.cur_goal_xy)
                observations = np.asarray(observations, dtype=np.float32)
                goals = np.asarray(goals)
                reward_targets = np.exp(
                    -np.linalg.norm(next_obs[:, None, :2] - goals[None], axis=2) / 20)
                weights = learner.tensor((inverse_design @ reward_targets).T)
                weights[:, -1] = 0
                guidance = .5 * weights * learner.flow.span * guidance_strength
                active = np.ones(stop - start, dtype=bool)
                for _ in range(horizon):
                    observation = learner.tensor(observations)
                    if planner in ('legacy-guidance', 'cov-g'):
                        outcomes = learner.flow.sample(observation, rng, guidance=guidance, step_clip=outcome_clip,
                                                       guidance_method='cov-g' if planner == 'cov-g' else 'legacy')
                    else:
                        bank = learner.flow.sample(observation.repeat_interleave(candidates, dim=0), rng,
                                                   step_clip=outcome_clip).reshape(len(observation), candidates, -1)
                        best = (bank * weights[:, None]).sum(dim=-1).argmax(dim=1)
                        outcomes = bank[torch.arange(len(observation), device=learner.device), best]
                    context = torch.cat((observation, outcomes), dim=1)
                    normalized = learner.readout.sample(context, rng, step_clip=readout_clip)
                    actions = (learner.action_low + (normalized + 1) * .5 * learner.action_span).cpu().numpy()
                    actions = np.clip(actions, -1, 1)
                    for j in np.flatnonzero(active):
                        obs, reward, terminated, truncated, info = environments[j].step(actions[j])
                        observations[j] = obs
                        i = start + j
                        returns[i] += reward
                        dense_returns[i] += np.exp(-np.linalg.norm(obs[:2] - goals[j]) / 20)
                        lengths[i] += 1
                        if terminated or truncated:
                            successes[i] = bool(info['success'])
                            active[j] = False
                            progress.update()
                    if not active.any():
                        break
                # For an explicitly shortened diagnostic horizon, retain the
                # final step's success value as the official evaluator does.
                for j in np.flatnonzero(active):
                    successes[start + j] = bool(environments[j].unwrapped.compute_success())
                    progress.update()
            finally:
                for env in environments:
                    env.close()
    task_success = {str(task): float(successes[goal_ids == task].mean())
                    for task in np.unique(goal_ids)}
    row = dict(round=learner.round, updates=learner.flow.steps, mean_return=float(returns.mean()),
               success_rate=float(np.mean(list(task_success.values()))),
               task_success_rates=task_success, horizon=horizon, candidates=candidates,
               planner=planner, outcome_clip=outcome_clip, readout_clip=readout_clip,
               protocol='OGBench official goal resets and success termination; mean success over tasks')
    if planner in ('legacy-guidance', 'cov-g'):
        row['guidance_strength'] = guidance_strength
    return row, dict(returns=returns, dense_returns=dense_returns, success=successes,
                     goal_ids=goal_ids, lengths=lengths)
