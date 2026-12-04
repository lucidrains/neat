import std/[
  assertions,
  options,
  sets,
  tables
]

import ../neat/neat_nim

proc test_tournament() =
  let fitnesses = @[1.0'f32, 5.0'f32, 3.0'f32, 8.0'f32, 2.0'f32]
  let res = tournament(fitnesses, num_tournaments = 1, tournament_size = 3)

  assert res.len == 1
  let couple = res[0]
  assert couple.parent1.fitness >= couple.parent2.fitness
  assert couple.parent1.index in 0 ..< fitnesses.len
  assert couple.parent2.index in 0 ..< fitnesses.len
  assert couple.parent1.index != couple.parent2.index

  # all low(float32) and mixed low(float32) must still produce distinct parents
  for fits in [@[low(float32), low(float32), low(float32)], @[low(float32), 5.0'f32]]:
    let tied = tournament(fits, num_tournaments = 20, tournament_size = 2)
    assert tied.len == 20
    for c in tied:
      assert c.parent1.index in 0 ..< fits.len
      assert c.parent2.index in 0 ..< fits.len
      assert c.parent1.index != c.parent2.index

proc test_fuss_couples() =
  let fits = @[1.0'f32, 2.0'f32, 3.0'f32, 10.0'f32]
  let couples = fuss_couples(fits, 10)
  assert couples.len == 10
  for c in couples:
    assert c.parent1.index in 0 ..< fits.len
    assert c.parent2.index in 0 ..< fits.len

  let same_fits = @[5.0'f32, 5.0'f32, 5.0'f32]
  let same_couples = fuss_couples(same_fits, 5)
  assert same_couples.len == 5
  for c in same_couples:
    assert c.parent1.index in 0 ..< same_fits.len
    assert c.parent2.index in 0 ..< same_fits.len

proc test_sample_waiting_time() =
  assert sample_waiting_time(0.0) == int.high
  assert sample_waiting_time(-0.1) == int.high
  assert sample_waiting_time(1e-18) == int.high # below float64 machine epsilon
  assert sample_waiting_time(1.0) == 1
  assert sample_waiting_time(1.5) == 1

  for _ in 0 ..< 1000:
    let w = sample_waiting_time(0.5)
    assert w >= 1

proc test_topology_construction() =
  let top_empty_id = add_topology(2, 1, @[])
  let info_empty = get_topology_info(top_empty_id)
  assert info_empty.total_innovated_nodes == 3
  assert info_empty.total_innovated_edges == 2

  let top_multi_id = add_topology(2, 1, @[3, 3])
  let info_multi = get_topology_info(top_multi_id)
  assert info_multi.total_innovated_nodes == 9
  assert info_multi.total_innovated_edges == 20

  # python-facing add_node / add_edge by top_id
  let new_node = add_node(top_empty_id)
  assert new_node == 3
  let new_edge = add_edge(top_empty_id, 0, new_node)
  assert new_edge == 2

proc test_activation_and_aggregation() =
  let top_id = add_topology(2, 1, @[1])
  init_population(top_id, 2)
  let top = topologies[top_id]
  let nn = top.population[0]

  for i in 0 .. 2:
    assert not nn.meta_nodes[i].can_change_activation
    assert not nn.meta_nodes[i].can_change_aggregation

  assert nn.meta_nodes[3].can_change_activation
  assert nn.meta_nodes[3].can_change_aggregation
  assert nn.meta_nodes[3].aggregation == Aggregation.sum

  nn.meta_edges[0].disabled = true
  nn.meta_edges[1].disabled = true
  nn.meta_edges[2].disabled = false
  nn.meta_edges[2].weight = 2.0'f32
  nn.meta_edges[3].disabled = false
  nn.meta_edges[3].weight = 3.0'f32
  nn.meta_edges[4].disabled = false
  nn.meta_edges[4].weight = 1.0'f32

  nn.meta_nodes[3].bias = 0.5'f32
  nn.meta_nodes[3].activation = identity
  nn.meta_nodes[3].disabled = false
  nn.meta_nodes[2].bias = 0.0'f32
  nn.meta_nodes[2].activation = identity
  nn.meta_nodes[2].disabled = false

  let test_inputs = @[2.0'f32, 4.0'f32]
  let cases = [
    (Aggregation.sum, 16.5'f32),
    (Aggregation.product, 48.5'f32),
    (Aggregation.max, 12.5'f32),
    (Aggregation.min, 4.5'f32),
    (Aggregation.mean, 8.5'f32)
  ]

  for (aggregation, expected) in cases:
    nn.meta_nodes[3].aggregation = aggregation
    nn.cached_exec_trace = none(ExecTrace)

    let out_uncached = evaluate_nn_single(top_id, 0, test_inputs, use_exec_cache = false)
    let out_cached = evaluate_nn_single(top_id, 0, test_inputs, use_exec_cache = true)

    assert abs(out_uncached[0] - expected) < 1e-5'f32
    assert abs(out_cached[0] - expected) < 1e-5'f32

  # verify all 10 activations match between uncached reference and cached trace
  nn.meta_nodes[3].aggregation = Aggregation.sum
  nn.meta_edges[2].weight = 0.25'f32
  nn.meta_edges[3].weight = -0.15'f32
  for act in Activation:
    nn.meta_nodes[3].activation = act
    nn.cached_exec_trace = none(ExecTrace)
    let out_uncached = evaluate_nn_single(top_id, 0, test_inputs, use_exec_cache = false)
    let out_cached = evaluate_nn_single(top_id, 0, test_inputs, use_exec_cache = true)
    assert abs(out_uncached[0] - out_cached[0]) < 1e-5'f32

  let custom_hparams = MutationHyperParams(
    mutate_prob: 1.0,
    change_activation_prob: 1.0,
    change_aggregation_prob: 1.0,
    add_novel_edge_prob: 0.0,
    grow_edge_prob: 0.0,
    grow_node_prob: 0.0,
    toggle_meta_edge_prob: 0.0,
    add_remove_node_prob: 0.0
  )
  discard mutate_structure(top, 1, some(custom_hparams), force = true)
  assert top.population[1].meta_nodes[3].can_change_activation
  assert top.population[1].meta_nodes[3].can_change_aggregation

proc test_cycle_consistency_and_backprop() =
  # build a small graph with a hidden-to-hidden cycle and verify cached == uncached
  let top_id = add_topology(2, 1, @[2])
  init_population(top_id, 1)
  let top = topologies[top_id]
  let nn = top.population[0]

  for i in 0 ..< nn.meta_nodes.len:
    nn.meta_nodes[i].disabled = false
  for i in 0 ..< nn.meta_edges.len:
    nn.meta_edges[i].disabled = false

  # add mutual cycle 3 <-> 4
  let e1 = add_edge(top_id, 3, 4)
  let e2 = add_edge(top_id, 4, 3)
  nn.meta_edges.add(MetaEdge(topology_id: top_id, edge_id: e1, local_from_node_id: 3, local_to_node_id: 4, weight: 0.5'f32))
  nn.meta_edges.add(MetaEdge(topology_id: top_id, edge_id: e2, local_from_node_id: 4, local_to_node_id: 3, weight: -0.3'f32))
  nn.cached_exec_trace = none(ExecTrace)

  let x = @[0.7'f32, -0.4'f32]
  let y_uncached = evaluate_nn_single(top_id, 0, x, use_exec_cache = false)
  let y_cached = evaluate_nn_single(top_id, 0, x, use_exec_cache = true)
  assert abs(y_uncached[0] - y_cached[0]) < 1e-5'f32

  # verify backprop strictly decreases MSE loss across all aggregations
  for agg in Aggregation:
    let bp_top = add_topology(2, 1, @[2])
    init_population(bp_top, 1)
    let bnn = topologies[bp_top].population[0]
    for i in 3 ..< bnn.meta_nodes.len:
      bnn.meta_nodes[i].disabled = false
      bnn.meta_nodes[i].aggregation = agg
      bnn.meta_nodes[i].activation = tanh
    for i in 0 ..< bnn.meta_edges.len:
      bnn.meta_edges[i].disabled = false
      bnn.meta_edges[i].weight = 0.4'f32 + 0.1'f32 * i.float32
    bnn.cached_exec_trace = none(ExecTrace)

    let target = @[0.75'f32]
    let before = evaluate_nn_single(bp_top, 0, x, use_exec_cache = true)[0]
    let loss_before = 0.5'f32 * (before - target[0]) * (before - target[0])

    backprop_nn_single(bp_top, 0, x, target, learning_rate = 0.05'f32)
    let after = evaluate_nn_single(bp_top, 0, x, use_exec_cache = true)[0]
    let loss_after = 0.5'f32 * (after - target[0]) * (after - target[0])
    assert loss_after < loss_before

proc test_crossover_invariants() =
  let mut_hp = MutationHyperParams(
    mutate_prob: 1.0,
    grow_edge_prob: 0.7,
    grow_node_prob: 0.5,
    add_novel_edge_prob: 0.7,
    add_remove_node_prob: 0.5
  )
  let cross_hp = CrossoverHyperParams(
    prob_remove_disabled_node: 0.5,
    prob_inherit_all_excess_genes: 0.8
  )
  let top_id = add_topology(3, 2, @[4], mut_hp, cross_hp)
  init_population(top_id, 8)
  let top = topologies[top_id]

  for _ in 0 ..< 15:
    let (_, _, couples, targets) = select_and_tournament(@[top_id], @[1.0'f32, 2, 3, 4, 5, 6, 7, 8])
    crossover_and_add_to_population(@[top_id], couples, targets)
    mutate_all(@[top_id])

    for nn in top.population:
      # inputs/outputs always at indices 0 ..< 5
      for i in 0 ..< 5:
        assert nn.meta_nodes[i].node_id == i

      var seen_nodes = init_hash_set[int]()
      for n in nn.meta_nodes:
        assert n.node_id notin seen_nodes
        seen_nodes.incl(n.node_id)

      var seen_edges = init_hash_set[int]()
      for e in nn.meta_edges:
        assert e.edge_id notin seen_edges
        seen_edges.incl(e.edge_id)
        assert e.local_from_node_id in 0 ..< nn.meta_nodes.len
        assert e.local_to_node_id in 0 ..< nn.meta_nodes.len

when is_main_module:
  set_seed(42)
  test_tournament()
  test_fuss_couples()
  test_sample_waiting_time()
  test_topology_construction()
  test_activation_and_aggregation()
  test_cycle_consistency_and_backprop()
  test_crossover_invariants()
  echo "ALL NIM UNIT TESTS PASSED!"
