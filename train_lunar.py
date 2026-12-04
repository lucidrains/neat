# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "x-neat",
#     "gymnasium[box2d]",
#     "numpy>=2.2.5",
#     "tqdm",
#     "wandb[media]",
#     "fire",
#     "box2d-py",
#     "swig",
#     "moviepy>=1.0.3",
#     "rich",
# ]
#
# [tool.uv.sources]
# x-neat = { path = "." }
# ///

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
from random import randrange
from shutil import rmtree

import fire
import gymnasium as gym
import numpy as np
from tqdm import tqdm

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

# parallel skip-done env pool

class _EnvChunk:
    def __init__(self, env_name: str, count: int, discrete: bool):
        self.envs = [gym.make(env_name) for _ in range(count)]
        self.discrete = discrete
        obs_shape = self.envs[0].observation_space.shape

        self.obs = np.zeros((count, *obs_shape), dtype = np.float32)
        self.rew = np.zeros(count, dtype = np.float32)
        self.done = np.zeros(count, dtype = bool)

    def reset(self, seed: int | None, active: np.ndarray):
        self.done[:] = ~active
        self.rew[:] = 0.0

        for i, env in enumerate(self.envs):
            if active[i]:
                self.obs[i], _ = env.reset(seed = seed)

        return self.obs, self.done

    def step(self, actions):
        self.rew[:] = 0.0

        for i, env in enumerate(self.envs):
            if self.done[i]:
                continue

            action = int(actions[i]) if self.discrete else actions[i]
            obs, rew, terminated, truncated, _ = env.step(action)
            self.obs[i] = obs
            self.rew[i] = rew

            if terminated or truncated:
                self.done[i] = True

        return self.obs, self.rew, self.done

    def close(self):
        for env in self.envs:
            env.close()

def _env_worker(conn, env_name: str, count: int, discrete: bool):
    chunk = _EnvChunk(env_name, count, discrete)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == 'close':
                return
            if cmd == 'reset':
                conn.send(chunk.reset(*payload))
            elif cmd == 'step':
                conn.send(chunk.step(payload))
    finally:
        chunk.close()
        conn.close()

class ParallelEnvPool:
    def __init__(self, env_name: str, num_envs: int, num_workers: int | None = None):
        probe = gym.make(env_name)
        self.observation_space = probe.observation_space
        self.action_space = probe.action_space
        self.discrete = isinstance(self.action_space, gym.spaces.Discrete)
        probe.close()

        self.num_envs = num_envs
        self.num_workers = max(1, min(num_envs, default(num_workers, os.cpu_count() or 1)))

        if self.num_workers == 1:
            self.chunk = _EnvChunk(env_name, num_envs, self.discrete)
            self.conns = None
            self.procs = None
            return

        self.chunk = None
        self.obs = np.zeros((num_envs, *self.observation_space.shape), dtype = np.float32)
        self.rew = np.zeros(num_envs, dtype = np.float32)
        self.done = np.zeros(num_envs, dtype = bool)

        counts = [len(c) for c in np.array_split(np.arange(num_envs), self.num_workers)]
        offsets = np.cumsum([0, *counts])
        self.slices = list(zip(offsets[:-1], offsets[1:]))

        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []

        for count in counts:
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target = _env_worker,
                args = (child, env_name, count, self.discrete),
                daemon = True
            )
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

    def reset(self, seed: int | None = None, active_ids = None):
        if exists(active_ids):
            active = np.zeros(self.num_envs, dtype = bool)
            active[active_ids] = True
        else:
            active = np.ones(self.num_envs, dtype = bool)

        if exists(self.chunk):
            return self.chunk.reset(seed, active)

        for conn, (s0, s1) in zip(self.conns, self.slices):
            conn.send(('reset', (seed, active[s0:s1])))

        for conn, (s0, s1) in zip(self.conns, self.slices):
            self.obs[s0:s1], self.done[s0:s1] = conn.recv()

        return self.obs, self.done

    def step(self, actions):
        if exists(self.chunk):
            return self.chunk.step(actions)

        self.rew[:] = 0.0
        pending = []

        for conn, (s0, s1) in zip(self.conns, self.slices):
            if not self.done[s0:s1].all():
                conn.send(('step', actions[s0:s1]))
                pending.append((conn, s0, s1))

        for conn, s0, s1 in pending:
            self.obs[s0:s1], self.rew[s0:s1], self.done[s0:s1] = conn.recv()

        return self.obs, self.rew, self.done

    def close(self):
        if exists(self.chunk):
            self.chunk.close()
            self.chunk = None
            return

        if not exists(self.conns):
            return

        for conn in self.conns:
            try:
                conn.send(('close', None))
            except OSError:
                pass
            conn.close()

        for proc in self.procs:
            proc.join(timeout = 5.0)

        self.conns = None
        self.procs = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

# display table

def display_hyperparams(config: dict[str, dict[str, object]]):
    from rich.console import Console
    from rich.table import Table

    table = Table(
        title = 'neat lunar lander',
        title_style = 'bold yellow',
        border_style = 'bright_black',
        header_style = 'bold cyan'
    )

    table.add_column('group', style = 'yellow', justify = 'right')
    table.add_column('hyperparameter', style = 'cyan')
    table.add_column('value', style = 'green')

    for group_idx, (group, params) in enumerate(config.items()):
        if group_idx > 0:
            table.add_section()

        for i, (k, v) in enumerate(params.items()):
            table.add_row(group if i == 0 else '', k, str(v))

    Console().print(table)

# main training script

def train(
    num_generations: int = 250,
    pop_size: int = 250,

    # intervals
    record_every: int = 10,
    save_population_every: int = 100,

    # environment
    start_max_episode_len: int = 200,
    end_max_episode_len: int = 500,
    curriculum_generations: int = 200,
    num_rollouts_before_evo: int = 2,
    num_recurrent: int = 0,
    num_workers: int | None = None,
    temperature: float = 0.0,

    # selection
    frac_natural_selected: float = 0.15,
    tournament_size: int = 4,
    prob_weigh_complexity_as_fitness: float = 0.0025,
    simplicity_weight: float = 1.0,
    use_fuss: bool = False,
    fuss_eps: float = 1e-5,

    # islands
    num_islands: int = 5,
    migrate_every: int = 25,
    migrate_num: int = 5,
    reset_islands_every: int = 50,
    reset_islands_num: int = 1,

    # mutation
    mutate_prob: float = 0.95,
    use_self_adaptive_mutation: bool = False,
    use_fast_ga: bool = False,
    fast_ga_beta: float = 1.5,
    add_novel_edge_prob: float = 0.05,
    toggle_meta_edge_prob: float = 0.01,
    add_remove_node_prob: float = 1e-5,
    change_activation_prob: float = 0.001,
    change_edge_weight_prob: float = 0.25,
    replace_edge_weight_prob: float = 0.02,
    change_node_bias_prob: float = 0.1,
    replace_node_bias_prob: float = 0.02,
    grow_edge_prob: float = 1e-3,
    grow_node_prob: float = 5e-4,
    perturb_weight_strength: float = 0.1,
    perturb_bias_strength: float = 0.1,
    num_preserve_elites: int = 2,
    max_weight_magnitude: float = 5.0,

    # crossover
    prob_child_disabled_given_parent_cond: float = 0.75,
    prob_remove_disabled_node: float = 0.01,
    prob_inherit_all_excess_genes: float = 1.0,

    # brood and child local search
    child_local_search_size: int = 2,
    brood_size: int = 2,
    num_brood_rollouts: int = 1,
    prob_structural_brood: float | None = None,

    # system
    recording_folder: str = './recordings',
    recorded_population_folder: str = './recorded-populations',
    wandb_online: bool = False,
    continuous: bool = False
):
    import nimporter_plus
    nimporter_plus.compiler_args.append('-d:danger')

    import wandb
    from neat.neat import NEAT, get_prob_structural
    from neat.neat_nim import get_population_complexities

    env_name = 'LunarLanderContinuous-v3' if continuous else 'LunarLander-v3'

    selection_hyper_params = dict(
        frac_natural_selected = frac_natural_selected,
        tournament_size = tournament_size,
        use_fuss = use_fuss,
        fuss_eps = fuss_eps
    )

    mutation_hyper_params = dict(
        mutate_prob = mutate_prob,
        use_self_adaptive_mutation = use_self_adaptive_mutation,
        use_fast_ga = use_fast_ga,
        fast_ga_beta = fast_ga_beta,
        add_novel_edge_prob = add_novel_edge_prob,
        toggle_meta_edge_prob = toggle_meta_edge_prob,
        add_remove_node_prob = add_remove_node_prob,
        change_activation_prob = change_activation_prob,
        change_edge_weight_prob = change_edge_weight_prob,
        replace_edge_weight_prob = replace_edge_weight_prob,
        change_node_bias_prob = change_node_bias_prob,
        replace_node_bias_prob = replace_node_bias_prob,
        grow_edge_prob = grow_edge_prob,
        grow_node_prob = grow_node_prob,
        perturb_weight_strength = perturb_weight_strength,
        perturb_bias_strength = perturb_bias_strength,
        num_preserve_elites = num_preserve_elites,
        max_weight_magnitude = max_weight_magnitude
    )

    crossover_hyper_params = dict(
        prob_child_disabled_given_parent_cond = prob_child_disabled_given_parent_cond,
        prob_remove_disabled_node = prob_remove_disabled_node,
        prob_inherit_all_excess_genes = prob_inherit_all_excess_genes
    )

    # experiment tracking & output dirs

    wandb.init(project = 'lunar-neat', mode = 'online' if wandb_online else 'disabled')
    wandb.run.name = f'neat-{pop_size}'

    rmtree(recording_folder, ignore_errors = True)
    rmtree(recorded_population_folder, ignore_errors = True)

    rec_env = gym.wrappers.RecordVideo(
        env = gym.make(env_name, render_mode = 'rgb_array'),
        video_folder = recording_folder,
        name_prefix = 'lunar-video',
        episode_trigger = lambda _: True,
        disable_logger = True
    )

    with ParallelEnvPool(env_name, pop_size, num_workers = num_workers) as envs:
        display_hyperparams({
            'env': {
                'name': env_name,
                'pop_size': pop_size,
                'workers': envs.num_workers,
                'generations': num_generations,
                'islands': num_islands,
                'recurrent': num_recurrent,
                'temperature': 'continuous' if continuous else temperature
            },
            'search': {
                'brood_size': brood_size,
                'child_local_search_size': child_local_search_size,
                'brood_rollouts': num_brood_rollouts,
                'prob_structural_brood': f'{prob_structural_brood:.2%}' if exists(prob_structural_brood) else f'auto ({get_prob_structural(mutation_hyper_params):.1%})'
            },
            'selection': {
                'mode': f'fuss (eps={fuss_eps})' if use_fuss else f'tournament (size={tournament_size})',
                'frac_selected': frac_natural_selected,
                'elites': num_preserve_elites
            },
            'migration': {
                'migrate': f'{migrate_num} every {migrate_every} gens' if migrate_num > 0 else 'disabled',
                'reset_islands': f'{reset_islands_num} every {reset_islands_every} gens' if reset_islands_num > 0 else 'disabled'
            },
            'system': {
                'record_every': f'{record_every} gens',
                'record_folder': Path(recording_folder).resolve(),
                'wandb': 'online' if wandb_online else 'disabled'
            }
        })

        dim_state = envs.observation_space.shape[-1]
        num_actions = 2 if continuous else 4

        population = NEAT(
            dim_state, num_actions,
            pop_size = pop_size,
            mutation_hyper_params = mutation_hyper_params,
            crossover_hyper_params = crossover_hyper_params,
            selection_hyper_params = selection_hyper_params,
            num_islands = num_islands,
            num_recurrent = num_recurrent
        )

        def act(out):
            return np.clip(out, -1.0, 1.0) if continuous else out

        def rollout_population(pop_model, num_rollouts, max_len, seed, active_ids = None):
            total_fitnesses = np.zeros(pop_size, dtype = np.float32)

            for r in range(num_rollouts):
                pop_model.reset_recurrent_state()
                state, done = envs.reset(seed = seed + r, active_ids = active_ids)

                for _ in range(max_len):
                    if done.all():
                        break

                    actions = act(pop_model.forward(state, sample = not continuous, temperature = temperature))
                    state, reward, done = envs.step(actions)
                    total_fitnesses += reward

            return total_fitnesses / num_rollouts

        def record_agent(policy_index, episode_idx, seed = None):
            population.reset_recurrent_state()
            state, _ = rec_env.reset(seed = seed)

            while True:
                action = act(population.single_forward(policy_index, state, sample = not continuous, temperature = temperature))
                state, _, terminated, truncated, *_ = rec_env.step(action)
                if terminated or truncated:
                    break

            rec_env.close()

            if wandb_online:
                video = wandb.Video(f'{recording_folder}/lunar-video-episode-{episode_idx}.mp4', format = 'gif')
                wandb.log(dict(fittest_rollout = video))

        # evolution loop

        use_eval = brood_size > 1 or child_local_search_size > 1
        num_recorded = 0
        pbar = tqdm(range(num_generations))

        try:
            for gen in pbar:
                seed = randrange(int(1e7))
                max_len = int(np.interp(gen, [0, curriculum_generations], [start_max_episode_len, end_max_episode_len]))

                fitnesses = rollout_population(population, num_rollouts_before_evo, max_len, seed = seed)

                brood_eval = (
                    lambda m, ids: rollout_population(m, num_brood_rollouts, max_len, seed = seed, active_ids = ids)
                ) if use_eval else None

                population.genetic_algorithm_step(
                    fitnesses,
                    selection_hyper_params = selection_hyper_params,
                    mutation_hyper_params = mutation_hyper_params,
                    crossover_hyper_params = crossover_hyper_params,
                    migrate_num = migrate_num if divisible_by(gen + 1, migrate_every) else 0,
                    reset_islands_num = reset_islands_num if divisible_by(gen + 1, reset_islands_every) else 0,
                    prob_weigh_complexity_as_fitness = prob_weigh_complexity_as_fitness,
                    simplicity_weight = simplicity_weight,
                    brood_size = brood_size,
                    child_local_search_size = child_local_search_size,
                    prob_structural_brood = prob_structural_brood,
                    eval_fn = brood_eval
                )

                stats = population.stats()[0]
                nodes, edges = stats['total_innovated_nodes'], stats['total_innovated_edges']
                mean_complexity = np.mean(get_population_complexities(population.all_top_ids[0]))
                max_fit, mean_fit = fitnesses.max(), fitnesses.mean()

                wandb.log({
                    'max_fitness': max_fit,
                    'mean_pop_fitness': mean_fit,
                    'mean_complexity': mean_complexity,
                    **stats
                })

                pbar.set_description(f'C: {mean_complexity:.1f} | N: {nodes} E: {edges} | fitness: max {max_fit:.2f} | mean {mean_fit:.2f}')

                if divisible_by(gen + 1, record_every):
                    record_agent(population.champion_index, num_recorded, seed = seed)
                    num_recorded += 1

                if divisible_by(gen + 1, save_population_every):
                    population.save_json(f'{recorded_population_folder}/population.step.{gen + 1}')
        finally:
            rec_env.close()

if __name__ == '__main__':
    fire.Fire(train)
