"""Reward-free MiniGrid Playground with a fixed layout and zero-shot tasks."""

import numpy as np
import torch

from .features import FOURIER_DIM, fourier_features


ROOMS = 9
FEATURE_DIM = FOURIER_DIM + 2 * ROOMS + 2
TASKS = ('visit_room', 'pick_up_ball', 'deliver_ball')


def room_index(position):
    x, y = position
    if x in (6, 12) or y in (6, 12):
        return None
    return (y // 6) * 3 + x // 6


class Playground:
    def __init__(self, layout_seed, episode_steps):
        import gymnasium as gym
        import minigrid  # Registers the environments.
        from minigrid.core.world_object import Ball, Box, Door, Key

        self.env = gym.make('MiniGrid-Playground-v0', max_steps=episode_steps)
        self.layout_seed = layout_seed
        self.actions = int(self.env.action_space.n)
        self.door_type, self.object_types, self.ball_type = Door, (Ball, Box, Key), Ball
        try:
            self.initial = self.reset_to(0)
        except Exception:
            self.env.close()
            raise

    def reset_to(self, context, seed=0):
        self.env.reset(seed=self.layout_seed)
        world = self.env.unwrapped
        self.doors = [obj for obj in world.grid.grid if isinstance(obj, self.door_type)]
        self.objects = [obj for obj in world.grid.grid if isinstance(obj, self.object_types)]
        self.ball_index = next((i for i, obj in enumerate(self.objects)
                                if isinstance(obj, self.ball_type)), None)
        if self.ball_index is None:
            raise ValueError('This Playground layout has no ball. Choose another --seed.')
        obs = self.observe()
        ball_room = self.object_room(obs)
        start_room = room_index(tuple(world.agent_pos))
        # Choose a destination distinct from both the starting and ball rooms.
        self.goal_room = max((r for r in range(ROOMS) if r not in (ball_room, start_room)),
                             key=lambda r: abs(r // 3 - ball_room // 3) + abs(r % 3 - ball_room % 3))
        return obs

    def observe(self):
        world = self.env.unwrapped
        carried = world.carrying
        positions = {id(obj): (i % world.width, i // world.width)
                     for i, obj in enumerate(world.grid.grid) if obj is not None}
        values = [float(v) / 18 for v in world.agent_pos]
        values.extend(float(i == world.agent_dir) for i in range(4))
        values.extend(float(door.is_open) for door in self.doors)
        for obj in self.objects:
            pos = positions.get(id(obj))
            values.extend((pos[0] / 18, pos[1] / 18, 1., 0.) if pos is not None
                          else (0., 0., 0., float(obj is carried)))
        return np.asarray(values, dtype=np.float32)

    def object_room(self, observation):
        x, y, on_grid, _ = self.ball_state(observation)
        return room_index((round(float(x) * 18), round(float(y) * 18))) if on_grid else None

    def ball_state(self, observation):
        offset = 6 + len(self.doors) + 4 * self.ball_index
        return observation[offset:offset + 4]

    def task_features(self, observation):
        features = np.zeros(2 * ROOMS + 1, dtype=np.float32)
        agent_room = room_index(tuple(int(v) for v in np.rint(observation[:2] * 18)))
        ball_room = self.object_room(observation)
        if agent_room is not None:
            features[agent_room] = 1
        if ball_room is not None:
            features[ROOMS + ball_room] = 1
        features[-1] = self.ball_state(observation)[-1]
        return features

    def feature(self, observation, device, kernels):
        random_features = fourier_features(observation[None], device, kernels)[0]
        return np.concatenate((random_features[:-1], self.task_features(observation), random_features[-1:]))

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        return self.observe(), reward, terminated, truncated, info

    def close(self):
        self.env.close()


@torch.no_grad()
def evaluate_playground(learner, spec, episodes_per_task, seed):
    if episodes_per_task < 1:
        raise ValueError('Expected at least one Playground episode per task')
    horizon = spec['episode_steps']
    rng = torch.Generator(device=learner.device).manual_seed(seed)
    total = episodes_per_task * len(TASKS)
    envs = []
    try:
        for _ in range(total):
            envs.append(Playground(spec['seed'], horizon))
        goal_room = envs[0].goal_room
        indices = np.repeat([goal_room, 2 * ROOMS, ROOMS + goal_room], episodes_per_task)
        weights = learner.tensor(np.eye(FEATURE_DIM, dtype=np.float32)[FOURIER_DIM + indices])
        strength = spec.get('ogbench_guidance_strength', 1.)
        # Use normalized discounted occupancy for the unit indicator rewards.
        guidance = .5 * weights * learner.flow.span * (1 - learner.config.gamma) * strength
        observations = np.stack([env.initial for env in envs])
        returns = np.zeros(total)
        success = np.zeros(total, dtype=bool)
        for step in range(horizon):
            obs = learner.tensor(observations)
            if strength:
                outcomes = learner.flow.sample(obs, rng, guidance=guidance, guidance_method='cov-g')
            else:
                outcomes = learner.flow.sample(obs, rng)
            actions = learner.readout.sample(torch.cat((obs, outcomes), dim=1), rng).argmax(1).cpu().numpy()
            for i, env in enumerate(envs):
                observations[i], _, _, _, _ = env.step(int(actions[i]))
                hit = bool(env.task_features(observations[i])[indices[i]])
                success[i] |= hit
                returns[i] += learner.config.gamma ** step * hit
        returns *= (1 - learner.config.gamma) / (1 - learner.config.gamma ** horizon)
    finally:
        for env in envs:
            env.close()
    rates = success.reshape(len(TASKS), episodes_per_task).mean(axis=1)
    return (dict(round=learner.round, updates=learner.flow.steps, horizon=horizon, candidates=1,
                 success_rate=float(success.mean()), mean_return=float(returns.mean()), goal_room=goal_room,
                 task_success_rates=dict(zip(TASKS, map(float, rates))), guidance_strength=strength,
                 protocol='Fixed Playground layout; zero-shot room visit, ball pickup and ball delivery'),
            dict(returns=returns, success=success, task_ids=np.repeat(np.arange(len(TASKS)), episodes_per_task)))
