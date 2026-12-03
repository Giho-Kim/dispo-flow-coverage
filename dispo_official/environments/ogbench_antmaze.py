"""Adapt OGBench AntMaze to the upstream DiSPO AntMaze protocol."""

from pathlib import Path

import gym
import numpy as np

from .datasets import OfflineDataset


def dense_reward(observation, goal):
    return np.exp(-np.linalg.norm(observation[..., :2] - goal, axis=-1) / 20)


class OGBenchAntMaze(gym.Env):
    def __init__(self, env, seed, task_id=1):
        self.env = env
        self.task_id = task_id
        self.action_space = self._space(env.action_space)
        self.observation_space = self._space(env.observation_space)
        self.seed(seed)
        self.reset()

    @property
    def target_goal(self):
        return self.env.unwrapped.cur_goal_xy

    @staticmethod
    def _space(space):
        return gym.spaces.Box(space.low, space.high, dtype=np.float32)

    def seed(self, seed=None):
        self.next_seed = seed
        self.env.action_space.seed(seed)
        self.env.observation_space.seed(seed)
        return [seed]

    def reset(self):
        observation, _ = self.env.reset(seed=self.next_seed, options={'task_id': self.task_id})
        self.next_seed = None
        return observation

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        return observation, float(dense_reward(observation, self.target_goal)), terminated or truncated, info

    def render(self, mode='rgb_array', width=128, height=128):
        return self.env.render()

    def close(self):
        return self.env.close()


def load_ogbench_antmaze(dataset_id, seed):
    from ogbench import make_env_and_datasets
    from ogbench.utils import DEFAULT_DATASET_DIR, download_datasets, load_dataset

    if not dataset_id.startswith('antmaze-'):
        raise ValueError('The OGBench adapter supports AntMaze datasets')
    env = make_env_and_datasets(dataset_id, env_only=True, terminate_at_goal=False,
                                width=128, height=128)
    adapter = OGBenchAntMaze(env, seed)
    download_datasets([dataset_id])
    data = load_dataset(Path(DEFAULT_DATASET_DIR).expanduser() / f'{dataset_id}.npz')
    replay = OfflineDataset(data['observations'], data['actions'],
                            dense_reward(data['next_observations'], adapter.target_goal),
                            data['next_observations'], data['terminals'])
    return adapter, replay
