"""Reward-free InFOM pretraining and explicit GPI on balanced Four Rooms replay."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .core import resolve_device
from .offline_data import load_replay


def mlp(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, 128), nn.LayerNorm(128), nn.GELU(),
                         nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
                         nn.Linear(128, output_dim))


def integrate(field, noise, context, steps=10):
    state = noise
    time = noise.new_zeros((len(noise), 1))
    for step in range(steps):
        time.fill_(step / steps)
        state = (state + field(torch.cat((state, time, context), dim=-1)) / steps).clamp(-1 + 1e-5, 1 - 1e-5)
    return state


@torch.no_grad()
def evaluate(field, pairs, coords, transitions, goals, latent_dim, seed, banks=8, draws=16, aggregate="max"):
    rng = torch.Generator(device=coords.device).manual_seed(seed)
    intents = 32
    score_banks = []
    for _ in range(banks):
        latent = torch.randn(intents, latent_dim, device=coords.device, generator=rng)
        # Common random numbers reduce noise when comparing actions.
        noise = torch.randn(intents, draws, 2, device=coords.device, generator=rng)
        action_values = []
        for context in pairs.flatten(0, 1).split(8):
            n = len(context)
            context = torch.cat((context[:, None, None].expand(-1, intents, draws, -1),
                                 latent[None, :, None].expand(n, -1, draws, -1)), -1)
            future = integrate(field, noise.expand(n, -1, -1, -1).reshape(-1, 2), context.flatten(0, 2))
            # Coordinates span [-1,1] on an 11-cell side, so sigma=2 cells is 0.4.
            reward = (-((future[:, None] - coords[goals]).square().sum(-1)) / (2 * .4 ** 2)).exp()
            intent_values = reward.reshape(n, intents, draws, -1).mean(2)
            if aggregate == 'max':
                action_values.append(intent_values.amax(1))
            else:
                action_values.append(intent_values.mean(1))
        score_banks.append(torch.cat(action_values).reshape(*transitions.shape, -1))
    scores = torch.stack(score_banks)
    task = torch.arange(len(goals), device=coords.device).repeat_interleave(16)
    state = torch.zeros_like(task)
    reached = torch.zeros_like(task, dtype=torch.bool)
    for _ in range(64):
        bank = torch.randint(banks, task.shape, generator=rng, device=coords.device)
        action = scores[bank, state, :, task].argmax(1)
        state = transitions[state, action]
        reached |= state == goals[task]
    hits = reached.reshape(len(goals), 16).sum(1)
    return dict(goal_hits=hits.tolist(), episodes_per_goal=16, success=float(reached.float().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Continue from latest.pt in --output')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--updates', type=int, default=20000)
    parser.add_argument('--eval-every', type=int, default=5000)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gamma', type=float, default=.95)
    parser.add_argument('--latent-dim', type=int, default=8)
    parser.add_argument('--kl', type=float, default=.01)
    args = parser.parse_args()
    if min(args.updates, args.eval_every, args.batch_size, args.latent_dim) < 1:
        parser.error('Update counts, batch size, and latent dimension must be positive')
    if not 0 < args.gamma < 1 or not np.isfinite(args.kl) or args.kl < 0:
        parser.error('Expected 0 < gamma < 1 and finite, nonnegative KL weight')

    spec = dict(environment='fourrooms', seed=0, branching=1, features='state')
    replay = load_replay(args.offline_data, spec)
    from environments import FOURROOMS_GOALS, fourrooms_cells, fourrooms_transitions

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    rng = torch.Generator(device=device).manual_seed(args.seed)
    cells = fourrooms_cells()
    coords = torch.as_tensor(np.array(cells), device=device, dtype=torch.float32) / 5 - 1
    goals = torch.as_tensor([cells.index(goal) for goal in FOURROOMS_GOALS], device=device)
    transitions = torch.as_tensor(fourrooms_transitions().argmax(-1), device=device)
    states = torch.as_tensor(replay.arrays['observations'].argmax(1), device=device)
    actions = torch.as_tensor(replay.arrays['actions'], device=device).long()
    following = torch.as_tensor(replay.arrays['next_observations'].argmax(1), device=device)
    counts = torch.bincount(states * 4 + actions, minlength=len(cells) * 4).reshape(-1, 4)
    if not ((counts > 0).all() and (counts == counts[:, :1]).all()):
        parser.error('Sampling the next action uniformly requires balanced action counts at each state')
    pairs = torch.cat((coords[:, None].expand(-1, 4, -1),
                       torch.eye(4, device=device)[None].expand(len(cells), -1, -1)), -1)

    encoder = mlp(6, 2 * args.latent_dim).to(device)
    field = mlp(9 + args.latent_dim, 2).to(device)
    target = deepcopy(field).requires_grad_(False).eval()
    optimizer = torch.optim.Adam([*encoder.parameters(), *field.parameters()], lr=3e-4,
                                  fused=device.type == 'cuda')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    config = vars(args).copy()
    config.pop('resume')
    config.update(offline_data=str(args.offline_data.resolve()), output=str(args.output.resolve()))
    checkpoint = args.output / 'latest.pt'
    initial_update = 0
    if args.resume:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        for key in ('offline_data', 'device', 'batch_size', 'seed', 'gamma', 'latent_dim', 'kl'):
            if config[key] != saved['config'][key]:
                parser.error(f'Resume must preserve {key}')
        initial_update = saved['updates']
        if args.updates <= initial_update:
            parser.error('--updates must exceed the checkpoint update count')
        encoder.load_state_dict(saved['encoder'])
        field.load_state_dict(saved['field'])
        target.load_state_dict(saved['target'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['rng'])
        print(json.dumps(dict(event='resume', updates=initial_update, target=args.updates)), flush=True)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    loss_sum = torch.zeros(3, device=device)
    interval = 0
    for update in range(initial_update + 1, args.updates + 1):
        ids = torch.randint(len(states), (args.batch_size,), device=device, generator=rng)
        next_actions = torch.randint(4, ids.shape, device=device, generator=rng)
        current = pairs[states[ids], actions[ids]]
        successor = pairs[following[ids], next_actions]
        mean, log_std = encoder(successor).chunk(2, dim=-1)
        log_std = log_std.clamp(-5, 2)
        latent = mean + log_std.exp() * torch.randn(mean.shape, device=device, generator=rng)
        future_context = torch.cat((current, latent.detach()), -1)
        current = torch.cat((current, latent), -1)
        successor = torch.cat((successor, latent.detach()), -1)
        noise = torch.randn(args.batch_size, 2, device=device, generator=rng)
        time = torch.rand(args.batch_size, 1, device=device, generator=rng)
        observed = coords[states[ids]]
        with torch.no_grad():
            future_noise = torch.randn(noise.shape, device=device, generator=rng)
            endpoint = integrate(target, future_noise, successor)
            future = future_noise.lerp(endpoint, time)
            velocity = target(torch.cat((future, time, successor), -1))
        current_loss = (field(torch.cat((noise.lerp(observed, time), time, current), -1))
                        - (observed - noise)).square().mean()
        future_loss = (field(torch.cat((future, time, future_context), -1)) - velocity).square().mean()
        kl = (.5 * (mean.square() + (2 * log_std).exp() - 1 - 2 * log_std)).mean()
        loss = (1 - args.gamma) * current_loss + args.gamma * future_loss + args.kl * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(target.parameters()), list(field.parameters()), .005)
            loss_sum.add_(torch.stack((current_loss.detach(), future_loss.detach(), kl.detach())))
        interval += 1
        if update % args.eval_every and update != args.updates:
            continue
        metrics = evaluate(target, pairs, coords, transitions, goals, args.latent_dim, seed=93282)
        current_mean, future_mean, kl_mean = (loss_sum / interval).tolist()
        row = dict(updates=update, current_loss=current_mean, future_loss=future_mean, kl=kl_mean, **metrics)
        print(json.dumps(row), flush=True)
        with (args.output / 'metrics.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')
        torch.save(dict(config=config, updates=update, encoder=encoder.state_dict(), field=field.state_dict(),
                        target=target.state_dict(), optimizer=optimizer.state_dict(), rng=rng.get_state()),
                   checkpoint.with_suffix('.tmp'))
        checkpoint.with_suffix('.tmp').replace(checkpoint)
        interval = 0
        loss_sum.zero_()


if __name__ == '__main__':
    main()
