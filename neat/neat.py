from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from tqdm import tqdm

from torch_einops_utils import tree_map_tensor
from env_ssl_wrapper import StandardizeEnvWrapper, action_space_is_discrete

import nimporter_plus

if not any(arg in ('-d:release', '-d:danger') for arg in nimporter_plus.compiler_args):
    nimporter_plus.compiler_args.extend(('-d:release', '--opt:speed'))

from neat.neat_nim import (
    add_edge,
    add_node,
    add_topology,
    backprop_nn_single_buf,
    clone_nn,
    clone_nn_obj,
    crossover_and_add_to_population,
    evaluate_nn_single_into,
    evaluate_population,
    get_frozen_stats,
    get_population_complexities,
    get_population_connection_costs,
    get_population_json,
    get_population_modularity_q,
    get_topology_info,
    init_population as init_population_nim,
    migrate_islands as migrate_nim,
    mutate_all,
    mutate_selected_structural,
    mutate_selected_structural_forced,
    mutate_selected_weights,
    mutate_survivors,
    remove_topology,
    reset_top_islands as reset_islands_nim,
    save_json_to_file,
    select_and_tournament,
    set_frozen,
    set_frozen_subset,
    set_nn,
    set_seed as set_seed_nim
)

# helpers

def set_seed(seed: int):
    set_seed_nim(seed)

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def divisible_by(num, den):
    return (num % den) == 0

def bernoulli(p: float) -> bool:
    if p <= 0.:
        return False
    if p >= 1.:
        return True
    return np.random.random() < p

def unwrap_nim_fn(fn):
    # nimporter wraps exported procs to coerce buffer args; the buffer api handles this directly
    if not getattr(fn, '_is_nim_wrapped', False) or not exists(fn.__closure__):
        return fn
    return fn.__closure__[0].cell_contents

evaluate_population = unwrap_nim_fn(evaluate_population)
evaluate_nn_single_into = unwrap_nim_fn(evaluate_nn_single_into)
backprop_nn_single_buf = unwrap_nim_fn(backprop_nn_single_buf)

def to_contiguous_float32(state) -> tuple[np.ndarray, bool]:
    if type(state) is np.ndarray:
        if state.dtype == np.float32 and state.flags.c_contiguous:
            return state, False
        return np.ascontiguousarray(state, dtype = np.float32), False

    if torch.is_tensor(state):
        return np.ascontiguousarray(state.detach().cpu().numpy(), dtype = np.float32), True

    state = tree_map_tensor(lambda t: t.detach().cpu().numpy(), state)
    return np.ascontiguousarray(state, dtype = np.float32), False

def to_head_slice(head: int | slice | tuple[int, ...]) -> slice:
    if isinstance(head, slice):
        return head
    if isinstance(head, tuple):
        return slice(*head)
    if isinstance(head, int):
        return slice(head, head + 1)
    raise TypeError(f'unsupported head specifier: {type(head)}')

def head_indices(head: int | slice | tuple[int, ...] | list[int], dim: int) -> list[int]:
    if isinstance(head, int):
        return [head % dim if head < 0 else head]
    if isinstance(head, list):
        return [i % dim if i < 0 else i for i in head]
    return list(range(*to_head_slice(head).indices(dim)))

def slice_head(out, head):
    if not exists(head):
        return out
    return out[..., to_head_slice(head)]

def gumbel_sample(logits: np.ndarray, temperature: float = 1.):
    if temperature > 0.:
        noise = np.random.gumbel(scale = temperature, size = logits.shape).astype(np.float32)
        logits = logits + noise
    return logits.argmax(axis = -1).tolist()

def to_score_dict(scores, target_ids):
    if isinstance(scores, dict):
        return scores
    if len(scores) == len(target_ids):
        return dict(zip(target_ids, scores))
    return {i: scores[i] for i in target_ids}

STRUCTURAL_MUTATION_DEFAULTS = (
    ('add_novel_edge_prob', 5e-3),
    ('grow_edge_prob', 5e-4),
    ('grow_node_prob', 1e-5),
    ('toggle_meta_edge_prob', 0.05),
    ('change_activation_prob', 0.001),
    ('change_aggregation_prob', 0.001),
    ('add_remove_node_prob', 1e-5),
)

def get_prob_structural(mutation_hyper_params) -> float:
    if not isinstance(mutation_hyper_params, dict):
        return 0.1

    m_prob = mutation_hyper_params.get('mutate_prob', 0.95)
    no_struct = 1.0
    for key, default_prob in STRUCTURAL_MUTATION_DEFAULTS:
        no_struct *= 1.0 - mutation_hyper_params.get(key, default_prob)

    return float(np.clip(m_prob * (1.0 - no_struct), 0.0, 1.0))

# topology

class Topology:
    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        pop_size: int,
        num_hiddens: int | list[int] | tuple[int, ...] = 32,
        shape: tuple[int, ...] | None = None,
        mutation_hyper_params = None,
        crossover_hyper_params = None,
        selection_hyper_params = None,
        num_islands: int = 1,
        num_recurrent: int = 0
    ):
        self.id = None

        if isinstance(num_hiddens, int):
            num_hiddens = (num_hiddens,)

        self.pop_size = pop_size
        self.num_islands = num_islands
        self.shape = shape
        self.mutation_hyper_params = mutation_hyper_params

        if exists(shape):
            assert len(shape) == num_inputs

        self.id = add_topology(
            num_inputs,
            num_outputs,
            num_hiddens,
            mutation_hyper_params,
            crossover_hyper_params,
            selection_hyper_params,
            num_islands,
            num_recurrent
        )

        init_population_nim(self.id, pop_size)

    def init_population(self, pop_size: int):
        return init_population_nim(self.id, pop_size)

    def add_neuron(self) -> int:
        return add_node(self.id)

    def add_synapse(self, from_id: int, to_id: int) -> int:
        return add_edge(self.id, from_id, to_id)

    def __del__(self):
        try:
            if exists(self.id):
                remove_topology(self.id)
        except Exception:
            pass

# network

class Network:
    def __init__(self, pop: GeneticAlgorithm, index: int):
        self.pop = pop
        self.index = index

    def forward(self, state, *args, **kwargs):
        return self.pop.single_forward(self.index, state, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def reset(self):
        self.pop.reset_recurrent_state()

    def __repr__(self):
        return f'Network(index = {self.index})'

# genetic algorithm

class GeneticAlgorithm:
    def __init__(
        self,
        connection_cost_penalty: float = 0.0,
        connection_cost_squared: bool = True
    ):
        self.champion_index: int | None = None
        self.connection_cost_penalty = connection_cost_penalty
        self.connection_cost_squared = connection_cost_squared

    def reset_recurrent_state(self):
        pass

    def stats(self):
        return [get_topology_info(top_id) for top_id in self.all_top_ids]

    def to_json(self):
        return [get_population_json(top_id) for top_id in self.all_top_ids]

    def save_json(self, filename):
        for top_id in self.all_top_ids:
            save_json_to_file(top_id, f'{filename}.id.{top_id}.json')

    def __getitem__(self, index: int) -> Network:
        return Network(self, index)

    def freeze(
        self,
        frozen: bool = True,
        node_ids: list[int] | None = None,
        edge_ids: list[int] | None = None,
        except_outputs: int | list[int] | tuple[int, ...] | None = None,
        except_heads: int | list[int] | tuple[int, ...] | None = None
    ):
        except_outputs = default(except_outputs, except_heads)
        except_indices = [except_outputs] if isinstance(except_outputs, int) else list(default(except_outputs, []))

        for top_id in self.all_top_ids:
            if not exists(node_ids) and not exists(edge_ids):
                set_frozen(top_id, frozen, except_indices)
            else:
                set_frozen_subset(top_id, default(node_ids, []), default(edge_ids, []), frozen)

        return self

    def unfreeze(
        self,
        node_ids: list[int] | None = None,
        edge_ids: list[int] | None = None
    ):
        return self.freeze(frozen = False, node_ids = node_ids, edge_ids = edge_ids)

    @property
    def frozen_stats(self):
        return [get_frozen_stats(top_id) for top_id in self.all_top_ids]

    @property
    def champion(self) -> Network:
        assert exists(self.champion_index), 'must call genetic_algorithm_step with fitnesses before accessing champion'
        return self[self.champion_index]

    def connection_costs(self, squared: bool = True):
        return [get_population_connection_costs(top_id, squared = squared) for top_id in self.all_top_ids]

    def modularities(self):
        return [get_population_modularity_q(top_id) for top_id in self.all_top_ids]

    def seed_from_champion(self):
        assert exists(self.champion_index), 'must call genetic_algorithm_step with fitnesses before accessing champion'
        pop_size = len(self.output) if hasattr(self, 'output') else self.top.pop_size

        for top_id in self.all_top_ids:
            champ_nn = clone_nn(top_id, self.champion_index)
            for i in range(pop_size):
                set_nn(top_id, i, clone_nn_obj(champ_nn))

    def _clone_targets(self, target_nn_ids):
        return {
            tid: [clone_nn(top_id, tid) for top_id in self.all_top_ids]
            for tid in target_nn_ids
        }

    def _search_child_weights(self, target_nn_ids, child_local_search_size, mutation_hyper_params, eval_fn):
        base_arch = self._clone_targets(target_nn_ids) if child_local_search_size > 1 else None
        best_scores = {}
        best_offsprings = {}

        for k in range(child_local_search_size):
            if k > 0:
                is_last = k == child_local_search_size - 1
                for tid in target_nn_ids:
                    for top_id, base_nn in zip(self.all_top_ids, base_arch[tid]):
                        set_nn(top_id, tid, base_nn if is_last else clone_nn_obj(base_nn))

            mutate_selected_weights(self.all_top_ids, target_nn_ids, mutation_hyper_params)
            scores = to_score_dict(eval_fn(self, target_nn_ids), target_nn_ids)

            for tid in target_nn_ids:
                score = scores[tid]
                if k == 0 or score > best_scores[tid]:
                    best_scores[tid] = score
                    best_offsprings[tid] = [clone_nn(top_id, tid) for top_id in self.all_top_ids]

        return best_scores, best_offsprings

    def genetic_algorithm_step(
        self,
        fitnesses,
        selection_hyper_params = None,
        mutation_hyper_params = None,
        crossover_hyper_params = None,
        migrate_num: int = 0,
        reset_islands_num: int = 0,
        reset_islands_tournament_size: int = 3,
        prob_weigh_complexity_as_fitness: float = 0.0,
        simplicity_weight: float = 1.0,
        connection_cost_penalty: float | None = None,
        connection_cost_squared: bool | None = None,
        eps: float = 1e-8,
        brood_size: int = 1,
        child_local_search_size: int = 1,
        prob_structural_brood: float | None = None,
        eval_fn = None
    ):
        # 1. fitness shaping: optional simplicity and connection cost pressure

        fitnesses, _ = to_contiguous_float32(fitnesses)
        raw_champ_idx = int(np.argmax(fitnesses))

        connection_cost_penalty = default(connection_cost_penalty, self.connection_cost_penalty)
        connection_cost_squared = default(connection_cost_squared, self.connection_cost_squared)

        if bernoulli(prob_weigh_complexity_as_fitness):
            complexities = np.asarray(get_population_complexities(self.all_top_ids[0]), dtype = np.float32)
            fitnesses = fitnesses + simplicity_weight / (complexities + eps)

        if connection_cost_penalty > 0.0:
            costs = np.asarray(
                get_population_connection_costs(self.all_top_ids[0], squared = connection_cost_squared),
                dtype = np.float32
            )
            fitnesses = fitnesses - connection_cost_penalty * costs

        # 2. selection and tournament pairing

        fitnesses_list = fitnesses.tolist()
        selected_indices, selected_fitnesses, couples, target_nn_ids = select_and_tournament(
            self.all_top_ids,
            fitnesses_list,
            selection_hyper_params
        )

        # remap champion to its post-selection island slot

        num_islands = getattr(getattr(self, 'top', None), 'num_islands', 1)
        island_pop_size = len(fitnesses) // num_islands
        num_sel_per_island = len(selected_indices) // num_islands

        if raw_champ_idx in selected_indices:
            sel_pos = selected_indices.index(raw_champ_idx)
        else:
            sel_pos = int(np.argmax(selected_fitnesses))

        island_id, rank = divmod(sel_pos, num_sel_per_island)
        self.champion_index = island_id * island_pop_size + rank

        # 3. produce offspring (with optional brood competition and child local search)

        use_eval = (brood_size > 1 or child_local_search_size > 1) and exists(eval_fn) and len(target_nn_ids) > 0

        if use_eval:
            if brood_size > 1:
                eff_mut_hparams = default(mutation_hyper_params, getattr(getattr(self, 'top', None), 'mutation_hyper_params', None))
                p_struct = default(prob_structural_brood, get_prob_structural(eff_mut_hparams))
                is_structural = [bernoulli(p_struct) for _ in target_nn_ids]

                structural_targets = [tid for tid, s in zip(target_nn_ids, is_structural) if s]
                structural_couples = [c for c, s in zip(couples, is_structural) if s]
                parametric_targets = [tid for tid, s in zip(target_nn_ids, is_structural) if not s]
                parametric_couples = [c for c, s in zip(couples, is_structural) if not s]

            best_scores = {}
            best_offsprings = {}

            for b in range(brood_size):
                if brood_size > 1:
                    if structural_targets:
                        crossover_and_add_to_population(self.all_top_ids, structural_couples, structural_targets, crossover_hyper_params)
                        mutate_selected_structural_forced(self.all_top_ids, structural_targets, mutation_hyper_params)
                    if parametric_targets:
                        crossover_and_add_to_population(self.all_top_ids, parametric_couples, parametric_targets, crossover_hyper_params)
                else:
                    crossover_and_add_to_population(self.all_top_ids, couples, target_nn_ids, crossover_hyper_params)
                    mutate_selected_structural(self.all_top_ids, target_nn_ids, mutation_hyper_params)

                sib_scores, sib_offsprings = self._search_child_weights(
                    target_nn_ids,
                    child_local_search_size,
                    mutation_hyper_params,
                    eval_fn
                )

                for tid in target_nn_ids:
                    score = sib_scores[tid]
                    if b == 0 or score > best_scores[tid]:
                        best_scores[tid] = score
                        best_offsprings[tid] = sib_offsprings[tid]

            for tid in target_nn_ids:
                for top_id, offspring in zip(self.all_top_ids, best_offsprings[tid]):
                    set_nn(top_id, tid, offspring)

            mutate_survivors(self.all_top_ids, mutation_hyper_params, selection_hyper_params)
        else:
            crossover_and_add_to_population(self.all_top_ids, couples, target_nn_ids, crossover_hyper_params)
            mutate_all(self.all_top_ids, mutation_hyper_params)

        # 4. island migration and periodic island reset

        if migrate_num > 0:
            migrate_nim(self.all_top_ids, migrate_num)

        if reset_islands_num > 0:
            reset_islands_nim(
                self.all_top_ids,
                fitnesses_list,
                reset_islands_num,
                reset_islands_tournament_size,
                selection_hyper_params,
                crossover_hyper_params,
                mutation_hyper_params
            )

# neat

TIME_DIMS = {None: 0, 'raw': 1, 'sin_cos': 2}

class NEAT(GeneticAlgorithm):
    def __init__(
        self,
        *dims: int,
        pop_size: int,
        mutation_hyper_params = None,
        crossover_hyper_params = None,
        selection_hyper_params = None,
        num_islands: int = 1,
        num_recurrent: int = 0,
        connection_cost_penalty: float = 0.0,
        connection_cost_squared: bool = True,
        time_mode: str | None = None,
        time_freq: float = 1.0
    ):
        assert len(dims) >= 2, 'must specify at least input and output dimensions'
        assert time_mode in TIME_DIMS, f'unsupported time_mode: {time_mode!r}'

        super().__init__(
            connection_cost_penalty = connection_cost_penalty,
            connection_cost_squared = connection_cost_squared
        )

        dim_in = dims[0]
        dim_out = dims[-1]
        dim_hiddens = list(dims[1:-1])

        self.dim_in = dim_in
        self.dim_out = dim_out
        self.pop_size = pop_size
        self.num_recurrent = num_recurrent
        self.time_mode = time_mode
        self.time_freq = time_freq
        self.time_dim = TIME_DIMS[time_mode]
        self.time = 0.0

        total_in = dim_in + self.time_dim + num_recurrent
        total_out = dim_out + num_recurrent

        self.output = np.empty((pop_size, total_out), dtype = np.float32)
        self.single_output = np.empty(total_out, dtype = np.float32)

        self._input_buf = np.zeros((pop_size, total_in), dtype = np.float32) if (self.time_dim > 0 or num_recurrent > 0) else None
        self._single_input_buf = np.zeros(total_in, dtype = np.float32) if (self.time_dim > 0 or num_recurrent > 0) else None

        self.recurrent_state: np.ndarray | None = None
        self.single_recurrent_state: np.ndarray | None = None

        self.top = Topology(
            dim_in + self.time_dim,
            dim_out,
            num_hiddens = dim_hiddens,
            pop_size = pop_size,
            mutation_hyper_params = mutation_hyper_params,
            crossover_hyper_params = crossover_hyper_params,
            selection_hyper_params = selection_hyper_params,
            num_islands = num_islands,
            num_recurrent = num_recurrent
        )

        self.all_top_ids = [self.top.id]

    @property
    def router(self) -> TaskRouter:
        if not hasattr(self, '_router'):
            self._router = TaskRouter(self)
        return self._router

    def register_task(self, *args, **kwargs):
        return self.router.register(*args, **kwargs)

    def freeze_task(self, *args, **kwargs):
        return self.router.freeze(*args, **kwargs)

    def reset_recurrent_state(self):
        self.recurrent_state = None
        self.single_recurrent_state = None
        self.time = 0.0

    def _resolve_index(self, index: int) -> int:
        if index < 0:
            index += self.pop_size
        if not (0 <= index < self.pop_size):
            raise IndexError(f'network index {index} out of range for pop_size {self.pop_size}')
        return index

    def _fill_time(self, buf: np.ndarray, t: float):
        start = self.dim_in
        if self.time_mode == 'raw':
            buf[..., start] = t
        elif self.time_mode == 'sin_cos':
            angle = 2.0 * np.pi * self.time_freq * t
            buf[..., start] = np.sin(angle)
            buf[..., start + 1] = np.cos(angle)

    def _prepare_input(self, state: np.ndarray, buf: np.ndarray | None, rec_state: np.ndarray | None, t: float) -> np.ndarray:
        if not exists(buf):
            return state

        buf[..., :self.dim_in] = state

        if self.time_dim > 0:
            self._fill_time(buf, t)

        if self.num_recurrent > 0:
            buf[..., -self.num_recurrent:] = rec_state if exists(rec_state) else 0.0

        return buf

    @staticmethod
    def _finalize_output(out: np.ndarray, head, sample: bool, temperature: float, is_torch: bool):
        out = slice_head(out, head)

        if sample:
            return gumbel_sample(out, temperature = temperature)

        out = out.copy()
        return torch.from_numpy(out) if is_torch else out

    def single_forward(
        self,
        index: int,
        state,
        sample: bool = False,
        temperature: float = 1.,
        head: int | slice | tuple[int, int] | None = None,
        task: str | tuple[object, object] | None = None,
        dt: float = 0.02,
        time: float | None = None
    ):
        if exists(task):
            return self.router.single_forward(
                index, state, task,
                sample = sample,
                temperature = temperature,
                dt = dt,
                time = time
            )

        index = self._resolve_index(index)
        state, is_torch = to_contiguous_float32(state)

        t = default(time, self.time)
        inp = self._prepare_input(state, self._single_input_buf, self.single_recurrent_state, t)
        self.time = t + dt

        evaluate_nn_single_into(self.top.id, index, inp, self.single_output)

        out = self.single_output
        if self.num_recurrent > 0:
            self.single_recurrent_state = out[-self.num_recurrent:].copy()
            out = out[:-self.num_recurrent]

        return self._finalize_output(out, head, sample, temperature, is_torch)

    def forward(
        self,
        state,
        sample: bool = False,
        temperature: float = 1.,
        head: int | slice | tuple[int, int] | None = None,
        task: str | tuple[object, object] | None = None,
        dt: float = 0.02,
        time: float | None = None
    ):
        if exists(task):
            return self.router.forward(
                state, task,
                sample = sample,
                temperature = temperature,
                dt = dt,
                time = time
            )

        state, is_torch = to_contiguous_float32(state)

        t = default(time, self.time)
        inp = self._prepare_input(state, self._input_buf, self.recurrent_state, t)
        self.time = t + dt

        evaluate_population(self.top.id, inp, self.output)

        out = self.output
        if self.num_recurrent > 0:
            self.recurrent_state = out[:, -self.num_recurrent:].copy()
            out = out[:, :-self.num_recurrent]

        return self._finalize_output(out, head, sample, temperature, is_torch)

    def backprop(
        self,
        index: int,
        state,
        target,
        learning_rate: float = 0.01
    ):
        index = self._resolve_index(index)
        state, _ = to_contiguous_float32(state)
        target, _ = to_contiguous_float32(target)

        backprop_nn_single_buf(self.top.id, index, state, target, learning_rate)

# task routing

class TaskRouter:
    def __init__(self, neat: NEAT):
        self.neat = neat
        self.tasks = {}

    def register(
        self,
        name: str,
        output_head: int | slice | tuple[int, int] | None = None,
        input_head: int | slice | tuple[int, int] | None = None,
        head: int | slice | tuple[int, int] | None = None
    ):
        self.tasks[name] = {
            'input_head': input_head,
            'output_head': default(output_head, head)
        }
        return self

    def _resolve_task(self, task: str | tuple[object, object]):
        if isinstance(task, tuple) and len(task) == 2:
            return task
        assert task in self.tasks, f'Task {task!r} not found'
        cfg = self.tasks[task]
        return cfg['input_head'], cfg['output_head']

    def embed_input(self, state, input_head):
        if not exists(input_head):
            return state

        state_np, is_torch = to_contiguous_float32(state)
        full_state = np.zeros((*state_np.shape[:-1], self.neat.dim_in), dtype = np.float32)
        full_state[..., to_head_slice(input_head)] = state_np
        return torch.from_numpy(full_state) if is_torch else full_state

    def forward(self, state, task: str | tuple[object, object], *args, **kwargs):
        input_head, output_head = self._resolve_task(task)
        state = self.embed_input(state, input_head)
        return self.neat.forward(state, *args, head = output_head, **kwargs)

    def single_forward(self, index: int, state, task: str | tuple[object, object], *args, **kwargs):
        input_head, output_head = self._resolve_task(task)
        state = self.embed_input(state, input_head)
        return self.neat.single_forward(index, state, *args, head = output_head, **kwargs)

    def freeze(self, task: str, except_other_tasks: list[str] | None = None):
        assert task in self.tasks, f'Task {task!r} not found'

        except_outputs = []
        for other in default(except_other_tasks, ()):
            assert other in self.tasks, f'Task {other!r} not found'
            oh = self.tasks[other]['output_head']
            if exists(oh):
                except_outputs.extend(head_indices(oh, self.neat.dim_out))

        self.neat.freeze(except_outputs = except_outputs)
        return self

# behavior cloning

def behavior_clone(
    env,
    champion,
    mlp,
    save_path: str | Path = 'mlp.pt',
    *,
    iterations: int = 20,
    rollouts_per_iter: int = 4,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 1e-3,
    student_action_prob: float = 0.2,
    max_steps: int = 1000,
    target_ratio: float = 0.95,
    min_reward: float | None = None,
    discrete: bool | None = None,
    eval_every: int = 5,
    eval_episodes: int = 5,
    eval_seed: int = 42,
    device: str = 'cpu',
    show_progress: bool = True,
    verbose: bool = True
):
    if not isinstance(env, StandardizeEnvWrapper):
        env = StandardizeEnvWrapper(env, device = device)

    # resolve teacher policy callable and reset hook

    if isinstance(champion, GeneticAlgorithm):
        champion = champion.champion

    if isinstance(champion, Network):
        teacher_policy, teacher_reset = champion, champion.reset
    elif isinstance(champion, tuple) and len(champion) == 2:
        pop, idx = champion
        teacher_policy = lambda obs: pop.single_forward(idx, obs, sample = False)
        teacher_reset = pop.reset_recurrent_state
    elif callable(champion):
        teacher_policy, teacher_reset = champion, None
    else:
        raise ValueError(f'Unsupported champion type: {type(champion)}')

    discrete = default(discrete, action_space_is_discrete(env.action_space))
    device = torch.device(device)
    mlp = mlp.to(device)
    optimizer = Adam(mlp.parameters(), lr = lr)
    loss_fn = F.cross_entropy if discrete else F.mse_loss

    def action_from_teacher(t_out):
        if discrete:
            arr = t_out.detach().cpu().numpy() if torch.is_tensor(t_out) else np.asarray(t_out)
            return int(np.argmax(arr)) if arr.size > 1 else int(arr.item())
        return torch.as_tensor(t_out, dtype = torch.float32, device = device)

    def student_act(obs):
        with torch.no_grad():
            out = mlp(obs).squeeze(0)
        return int(out.argmax()) if discrete else out

    def evaluate(policy, reset_fn = None, num_episodes = eval_episodes, start_seed = eval_seed):
        rewards = []
        for episode in range(num_episodes):
            if callable(reset_fn):
                reset_fn()

            obs, _ = env.reset(seed = start_seed + episode)
            episode_reward = 0.0

            for _ in range(max_steps):
                obs, reward, *_ = env.step(policy(obs))
                episode_reward += float(reward.sum().item())
                if env.all_done:
                    break

            rewards.append(episode_reward)

        return float(np.mean(rewards)), float(np.std(rewards))

    # teacher baseline

    teacher_policy_fn = lambda obs: action_from_teacher(teacher_policy(obs.detach().squeeze(0).cpu().numpy()))
    teacher_reward, teacher_std = evaluate(teacher_policy_fn, reset_fn = teacher_reset)

    default_threshold = teacher_reward * target_ratio if teacher_reward >= 0. else teacher_reward * (2. - target_ratio)
    threshold = default(min_reward, default_threshold)

    if verbose:
        print(f'teacher reward: {teacher_reward:.2f} ± {teacher_std:.2f} | target: {threshold:.2f}')

    # dagger behavior cloning loop

    pbar = tqdm(range(iterations), desc = 'behavior cloning') if show_progress else range(iterations)
    all_states = []
    all_targets = []

    for it in pbar:
        for _ in range(rollouts_per_iter):
            if callable(teacher_reset):
                teacher_reset()

            obs, _ = env.reset()
            for _ in range(max_steps):
                obs_np = obs.detach().squeeze(0).cpu().numpy()
                teacher_action = action_from_teacher(teacher_policy(obs_np))

                all_states.append(obs.detach().squeeze(0).cpu())
                all_targets.append(teacher_action)

                action = student_act(obs) if (it > 0 and bernoulli(student_action_prob)) else teacher_action
                obs, *_ = env.step(action)
                if env.all_done:
                    break

        if not all_states:
            continue

        states_t = torch.stack(all_states).to(device)
        if discrete:
            targets_t = torch.tensor(all_targets, dtype = torch.long, device = device)
        else:
            targets_t = torch.stack(all_targets).to(device)

        num_samples = states_t.shape[0]
        curr_batch_size = min(batch_size, num_samples)

        mlp.train()
        for _ in range(epochs):
            perm = torch.randperm(num_samples, device = device)
            for start in range(0, num_samples, curr_batch_size):
                idx = perm[start:start + curr_batch_size]
                loss = loss_fn(mlp(states_t[idx]), targets_t[idx])

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if divisible_by(it + 1, eval_every) or it == iterations - 1:
            mlp.eval()
            student_reward, _ = evaluate(student_act)

            if student_reward >= threshold:
                if verbose:
                    print(f'reached target: mlp reward {student_reward:.2f} >= {threshold:.2f}')
                break

    save_path = Path(save_path)
    save_path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(mlp.state_dict(), save_path)

    if verbose:
        print(f'saved cloned mlp to {save_path}')

    return mlp
