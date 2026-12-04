import json
import numpy as np
import pytest
import torch

from neat import NEAT, set_seed

def test_neat():
    pop = NEAT(10, 16, 5, pop_size = 8, mutation_hyper_params = dict(mutate_prob = 0.25))
    action_logits = pop.forward(np.zeros((8, 10)))
    pop.genetic_algorithm_step(np.ones((8,)))

    assert action_logits.shape == (8, 5)

def test_clune_connection_costs_and_modularity():
    pop = NEAT(4, 8, 2, pop_size = 10)
    costs = pop.connection_costs(squared = True)
    mods = pop.modularities()

    assert len(costs) == 1 and len(costs[0]) == 10
    assert all(c >= 0.0 for c in costs[0])
    assert len(mods) == 1 and len(mods[0]) == 10
    assert all(-1.0 <= m <= 1.0 for m in mods[0])

    fits = np.random.randn(10).astype(np.float32)
    pop.genetic_algorithm_step(fits, connection_cost_penalty = 0.1)

    pop = NEAT(4, 1, pop_size = 10, connection_cost_penalty = 0.05)
    assert pop.connection_cost_penalty == 0.05
    pop.genetic_algorithm_step(fits)

def test_aggregation_and_activation_mutation():
    mutation_hyper_params = dict(
        mutate_prob = 1.0,
        change_activation_prob = 0.5,
        change_aggregation_prob = 0.5,
    )
    pop = NEAT(4, 8, 2, pop_size = 10, mutation_hyper_params = mutation_hyper_params)
    inputs = np.random.randn(10, 4).astype(np.float32)

    pop.genetic_algorithm_step(np.random.rand(10).astype(np.float32))
    out = pop.forward(inputs)

    assert out.shape == (10, 2)
    assert not np.isnan(out).any()

def test_champion_index_preserved_post_selection():
    pop = NEAT(4, 6, 2, pop_size = 8, num_islands = 2, mutation_hyper_params = dict(mutate_prob = 0.0))
    x = np.random.randn(4).astype(np.float32)
    before = np.stack([pop.single_forward(idx, x) for idx in range(pop.top.pop_size)])

    pop.genetic_algorithm_step(np.array([1., 2., 50., 3., 4., 100., 5., 6.], dtype = np.float32))

    assert pop.champion_index == 4
    np.testing.assert_allclose(pop.champion(x), before[5], rtol = 1e-6, atol = 1e-6)

def test_unfreeze_preserves_input_output_flags_and_no_duplicate_genes():
    mutation_hyper_params = dict(
        mutate_prob = 1.0,
        grow_edge_prob = 0.8,
        grow_node_prob = 0.5,
        add_novel_edge_prob = 0.5,
        add_remove_node_prob = 0.8,
        change_activation_prob = 0.5,
        change_aggregation_prob = 0.5,
    )
    crossover_hyper_params = dict(prob_remove_disabled_node = 1.0)
    pop = NEAT(3, 2, pop_size = 8, mutation_hyper_params = mutation_hyper_params, crossover_hyper_params = crossover_hyper_params)

    for _ in range(5):
        assert pop.freeze().unfreeze() is pop
        pop.genetic_algorithm_step(np.random.randn(8).astype(np.float32))

        for genes in json.loads(pop.to_json()[0])[2]:
            node_ids = [n['node_id'] for n in genes['meta_nodes']]
            edge_ids = [e['edge_id'] for e in genes['meta_edges']]

            assert len(node_ids) == len(set(node_ids))
            assert len(edge_ids) == len(set(edge_ids))
            assert set(range(5)) <= set(node_ids)
            assert all(not n['disabled'] and not n['can_disable'] for n in genes['meta_nodes'][:5])

def test_backprop_respects_frozen():
    pop = NEAT(3, 4, 2, pop_size = 4)
    x = np.random.randn(3).astype(np.float32)
    y = np.random.randn(2).astype(np.float32)

    pop.freeze()
    out_before = pop.single_forward(0, x).copy()
    pop.backprop(0, x, y, learning_rate = 0.1)
    np.testing.assert_allclose(pop.single_forward(0, x), out_before, rtol = 1e-6, atol = 1e-6)

    pop.unfreeze()
    pop.backprop(0, x, y, learning_rate = 0.1)
    assert not np.allclose(pop.single_forward(0, x), out_before)

@pytest.mark.parametrize('time_mode', ('raw', 'sin_cos'))
def test_time_inputs(time_mode):
    pop = NEAT(4, 2, pop_size = 2, time_mode = time_mode)
    assert pop.forward(np.zeros((2, 4), dtype = np.float32), time = 0.5).shape == (2, 2)

def test_forward_no_output_aliasing():
    pop = NEAT(4, 8, 2, pop_size = 6)
    x1 = np.ones((6, 4), dtype = np.float32)
    x2 = -np.ones((6, 4), dtype = np.float32)

    out1 = pop.forward(x1)
    snap1 = out1.copy()
    out2 = pop.forward(x2)

    np.testing.assert_allclose(out1, snap1)
    assert not np.allclose(out1, out2)

    t1 = pop.forward(torch.ones(6, 4))
    t1_snap = t1.clone()
    t2 = pop.forward(-torch.ones(6, 4))
    assert torch.allclose(t1, t1_snap)
    assert not torch.allclose(t1, t2)

def test_torch_gumbel_sampling():
    pop = NEAT(4, 8, 3, pop_size = 6)
    actions = pop.forward(torch.randn(6, 4), sample = True, temperature = 1.0)
    assert isinstance(actions, list) and len(actions) == 6
    assert all(isinstance(a, int) and 0 <= a < 3 for a in actions)

    single_action = pop.single_forward(0, torch.randn(4), sample = True, temperature = 0.5)
    assert isinstance(single_action, int) and 0 <= single_action < 3

def test_topology_add_neuron_and_synapse():
    pop = NEAT(2, 1, pop_size = 4)
    node_id = pop.top.add_neuron()
    edge_id = pop.top.add_synapse(0, node_id)

    assert node_id == 3
    assert edge_id == 2

def test_task_router_freeze_tuple_output_head():
    pop = NEAT(4, 4, pop_size = 4)
    pop.register_task('task_a', output_head = 0)
    pop.register_task('task_b', output_head = (1, 3)) # outputs 1 and 2, NOT 3

    pop.freeze_task('task_a', except_other_tasks = ['task_b'])

    genes = json.loads(pop.to_json()[0])[2][0]
    by_id = {n['node_id']: n['frozen'] for n in genes['meta_nodes']}

    # output nodes are at global ids 4, 5, 6, 7 (dim_in = 4)
    assert by_id[4] is True   # output 0 (task_a) frozen
    assert by_id[5] is False  # output 1 (task_b) unfrozen
    assert by_id[6] is False  # output 2 (task_b) unfrozen
    assert by_id[7] is True   # output 3 (not in task_b) frozen

def test_task_router_forwards_time_and_dt():
    pop = NEAT(4, 2, pop_size = 4, time_mode = 'raw')
    pop.register_task('t0', input_head = (0, 2), output_head = 0)

    x = np.ones((4, 2), dtype = np.float32)
    out_a = pop.forward(x, task = 't0', time = 0.5, dt = 0.1)
    assert pop.time == pytest.approx(0.6)

    pop.reset_recurrent_state()
    out_b = pop.forward(x, task = 't0', time = 0.5, dt = 0.1)
    np.testing.assert_allclose(out_a, out_b)

def test_negative_and_oob_indexing():
    pop = NEAT(3, 2, pop_size = 4)
    x = np.ones(3, dtype = np.float32)

    np.testing.assert_allclose(pop[-1](x), pop[3](x))

    with pytest.raises(IndexError):
        pop.single_forward(4, x)
    with pytest.raises(IndexError):
        pop.single_forward(-5, x)

def test_recurrent_and_time_combined():
    pop = NEAT(3, 6, 2, pop_size = 6, num_recurrent = 2, time_mode = 'sin_cos')
    x = np.random.randn(6, 3).astype(np.float32)

    out1 = pop.forward(x, dt = 0.05)
    assert out1.shape == (6, 2)
    assert pop.recurrent_state.shape == (6, 2)

    s1 = pop.single_forward(0, x[0], dt = 0.05)
    assert s1.shape == (2,)
    assert pop.single_recurrent_state.shape == (2,)

    pop.reset_recurrent_state()
    assert pop.recurrent_state is None
    assert pop.single_recurrent_state is None
    assert pop.time == 0.0

def test_selection_override_with_brood_and_island_reset():
    pop = NEAT(3, 4, 2, pop_size = 16, num_islands = 2)
    fits = np.arange(16, dtype = np.float32)

    pop.genetic_algorithm_step(
        fits,
        selection_hyper_params = dict(frac_natural_selected = 0.25, tournament_size = 2),
        brood_size = 2,
        reset_islands_num = 1,
        migrate_num = 1,
        eval_fn = lambda m, ids: {i: float(i) for i in ids}
    )

    out = pop.forward(np.zeros((16, 3), dtype = np.float32))
    assert out.shape == (16, 2)
    assert np.isfinite(out).all()

def test_deterministic_seeding():
    set_seed(1234)
    p1 = NEAT(4, 6, 2, pop_size = 8)
    x = np.ones((8, 4), dtype = np.float32)
    o1 = p1.forward(x)

    set_seed(1234)
    p2 = NEAT(4, 6, 2, pop_size = 8)
    o2 = p2.forward(x)

    np.testing.assert_allclose(o1, o2)
