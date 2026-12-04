import std/[
  algorithm,
  assertions,
  atomics,
  json,
  math,
  options,
  os,
  random,
  sequtils,
  sets,
  tables
]

import nimpy
import nimpy/[raw_buffers, py_types]
import jsony
import malebolgia

var master = create_master()

type
  Prob = range[0.0..1.0]

# rng (xoshiro256++ seeded via splitmix64)

type
  FastRng = object
    s: array[4, uint64]
    coin_bits: uint64
    coin_left: int
    spare_normal: float32
    spare_ready: bool

proc splitmix64(x: var uint64): uint64 {.inline.} =
  x += 0x9e3779b97f4a7c15'u64
  var z = x
  z = (z xor (z shr 30)) * 0xbf58476d1ce4e5b9'u64
  z = (z xor (z shr 27)) * 0x94d049bb133111eb'u64
  z xor (z shr 31)

proc seed_rng(rng: var FastRng, seed: uint64) =
  var x = seed
  for i in 0 .. 3:
    rng.s[i] = splitmix64(x)
  rng.coin_left = 0
  rng.spare_ready = false

var g_rng: FastRng
randomize()
g_rng.seed_rng(rand(uint64))

proc set_seed*(seed: int64) {.exportpy.} =
  randomize(seed)
  g_rng.seed_rng(cast[uint64](seed))

proc rotl(x: uint64, k: int): uint64 {.inline.} =
  (x shl k) or (x shr (64 - k))

proc next_u64(rng: var FastRng): uint64 {.inline.} =
  result = rotl(rng.s[0] + rng.s[3], 23) + rng.s[0]
  let t = rng.s[1] shl 17
  rng.s[2] = rng.s[2] xor rng.s[0]
  rng.s[3] = rng.s[3] xor rng.s[1]
  rng.s[1] = rng.s[1] xor rng.s[2]
  rng.s[0] = rng.s[0] xor rng.s[3]
  rng.s[2] = rng.s[2] xor t
  rng.s[3] = rotl(rng.s[3], 45)

proc next_float(rng: var FastRng): float {.inline.} =
  float(rng.next_u64() shr 11) * (1.0 / 9007199254740992.0)

proc coin_flip(rng: var FastRng): bool {.inline.} =
  if rng.coin_left == 0:
    rng.coin_bits = rng.next_u64()
    rng.coin_left = 64
  dec rng.coin_left
  result = (rng.coin_bits and 1'u64) != 0'u64
  rng.coin_bits = rng.coin_bits shr 1

proc coin_flip(): bool {.inline.} =
  g_rng.coin_flip()

proc satisfy_prob(rng: var FastRng, prob: Prob): bool {.inline.} =
  if prob <= 0.0: return false
  if prob >= 1.0: return true
  if prob == 0.5: return rng.coin_flip()
  rng.next_float() < prob

proc satisfy_prob(prob: Prob): bool {.inline.} =
  g_rng.satisfy_prob(prob)

proc random_normal(rng: var FastRng): float32 {.inline.} =
  # marsaglia polar method, 2 uniform float32s per 64-bit rng draw
  if rng.spare_ready:
    rng.spare_ready = false
    return rng.spare_normal

  var u, v, s: float32
  while true:
    let bits = rng.next_u64()
    u = float32(bits shr 40) * (2.0'f32 / 16777216.0'f32) - 1.0'f32
    v = float32((bits shr 16) and 0xFFFFFF'u64) * (2.0'f32 / 16777216.0'f32) - 1.0'f32
    s = u * u + v * v
    if s > 0.0'f32 and s < 1.0'f32:
      break

  let scale = sqrt(-2.0'f32 * ln(s) / s)
  rng.spare_normal = v * scale
  rng.spare_ready = true
  u * scale

proc random_normal(): float32 {.inline.} =
  g_rng.random_normal()

proc clamp_magnitude(x, max_magnitude: float32): float32 {.inline.} =
  max(min(x, max_magnitude), -max_magnitude)

# fast genetic algorithm - https://arxiv.org/abs/1703.03334

type
  PowerLawCache = object
    beta: float
    cdf: seq[float]

var scratch_power_law {.threadvar.}: PowerLawCache

proc sample_power_law(rng: var FastRng, half_len: int, beta: float): int =
  ## sample k from discrete power law P(k) ∝ k^{-β}, k ∈ [1, half_len]
  if half_len <= 1:
    return 1

  if scratch_power_law.beta != beta:
    scratch_power_law.beta = beta
    scratch_power_law.cdf.set_len(0)

  if scratch_power_law.cdf.len < half_len:
    var total = if scratch_power_law.cdf.len > 0: scratch_power_law.cdf[^1] else: 0.0
    for k in (scratch_power_law.cdf.len + 1) .. half_len:
      total += pow(k.float, -beta)
      scratch_power_law.cdf.add(total)

  let total = scratch_power_law.cdf[half_len - 1]
  let idx = lower_bound(scratch_power_law.cdf.to_open_array(0, half_len - 1), rng.next_float() * total)
  min(idx, half_len - 1) + 1

proc sample_waiting_time(rng: var FastRng, prob: float): int {.inline.} =
  ## geometric skip - number of trials until first success
  if prob <= 0.0: return int.high
  if prob >= 1.0: return 1
  let denom = ln(1.0 - prob)
  if denom >= 0.0: return int.high
  let skip_f = floor(ln(max(1.0 - rng.next_float(), 1e-15)) / denom)
  if skip_f >= float(int.high - 1): return int.high
  1 + skip_f.int

proc sample_waiting_time*(prob: float): int =
  g_rng.sample_waiting_time(prob)

proc sample_geom_skip(rng: var FastRng, inv_ln: float, limit: int): int {.inline.} =
  let skip_f = floor(ln(max(1.0 - rng.next_float(), 1e-15)) * inv_ln)
  if skip_f >= float(limit): return limit
  skip_f.int

template geom_loop_rng(rng: var FastRng, start_idx, end_idx: int, prob: float, idx: untyped, body: untyped) =
  if prob > 0.0 and start_idx < end_idx:
    if prob >= 1.0:
      for idx in start_idx ..< end_idx:
        body
    elif prob >= 0.25:
      for idx in start_idx ..< end_idx:
        if rng.satisfy_prob(prob):
          body
    else:
      let denom = ln(1.0 - prob)
      if denom < 0.0:
        let inv_ln = 1.0 / denom
        var idx = start_idx + rng.sample_geom_skip(inv_ln, end_idx - start_idx)
        while idx < end_idx:
          body
          let rem = end_idx - idx - 1
          if rem <= 0: break
          idx += 1 + rng.sample_geom_skip(inv_ln, rem)

# python buffer protocol

type
  NumpyArray[T] = object
    py_buf: RawPyBuffer
    has_buf: bool
    data: ptr UncheckedArray[T]
    ndim: int
    dim0: int
    dim1: int
    len: int

proc init_nd_array[T](ar: PyObject, writable: bool = true): NumpyArray[T] {.inline.} =
  let flags = cint(if writable: (PyBUF_WRITABLE or PyBUF_ND) else: PyBUF_ND)
  ar.get_buffer(result.py_buf, flags)
  result.has_buf = true

  if result.py_buf.itemsize != sizeof(T):
    result.py_buf.release()
    result.has_buf = false
    raise new_exception(ValueError, "expected contiguous buffer with itemsize " & $sizeof(T))

  result.ndim = result.py_buf.ndim.int
  let shape = cast[ptr UncheckedArray[Py_ssize_t]](result.py_buf.shape)
  if result.ndim >= 1: result.dim0 = shape[0].int
  if result.ndim >= 2: result.dim1 = shape[1].int

  result.len = result.py_buf.len.int div sizeof(T)
  result.data = cast[ptr UncheckedArray[T]](result.py_buf.buf)

proc release[T](nd: var NumpyArray[T]) {.inline.} =
  if nd.has_buf:
    nd.py_buf.release()
    nd.has_buf = false

# low-level memory helpers

template raw_ptr[T](s: openArray[T]): ptr UncheckedArray[T] =
  if s.len > 0: cast[ptr UncheckedArray[T]](s[0].unsafe_addr) else: nil

template ensure_len[T](s: var seq[T], req_len: int) =
  if s.len < req_len:
    s.set_len(req_len)

# activations & aggregations

proc sigmoid(x: float32): float32 {.inline.} =
  let xc = max(min(x, 60.0'f32), -60.0'f32)
  1.0'f32 / (1.0'f32 + exp(-xc))

proc relu(x: float32): float32 {.inline.} = max(x, 0.0'f32)
proc gauss(x: float32): float32 {.inline.} = exp(-min(x * x, 60.0'f32))
proc elu(x: float32): float32 {.inline.} = (if x >= 0.0'f32: x else: exp(max(x, -60.0'f32)) - 1.0'f32)
proc clamp_one(x: float32): float32 {.inline.} = max(min(x, 1.0'f32), -1.0'f32)

type
  Activation* = enum
    identity, sigmoid, tanh, relu, clamp, elu, gauss, sin, abs, cos

  # Sigma-Pi / product units & generalized propagation rules - Rumelhart, Hinton, McClelland (1986)
  Aggregation* = enum
    sum, product, max, min, mean

proc activate(act: Activation, input: float32): float32 {.inline, gcsafe, raises: [].} =
  case act
  of identity: input
  of sigmoid:  sigmoid(input)
  of tanh:     tanh(input)
  of relu:     relu(input)
  of clamp:    clamp_one(input)
  of elu:      elu(input)
  of gauss:    gauss(input)
  of sin:      sin(input)
  of abs:      abs(input)
  of cos:      cos(input)

proc d_activate(act: Activation, x: float32, y: float32): float32 {.inline, raises: [].} =
  case act
  of identity: 1.0'f32
  of sigmoid:  y * (1.0'f32 - y)
  of tanh:     1.0'f32 - y * y
  of relu:     (if x > 0.0'f32: 1.0'f32 else: 0.0'f32)
  of clamp:    (if x >= -1.0'f32 and x <= 1.0'f32: 1.0'f32 else: 0.0'f32)
  of elu:      (if x >= 0.0'f32: 1.0'f32 else: y + 1.0'f32)
  of gauss:    -2.0'f32 * x * y
  of sin:      cos(x)
  of cos:      -sin(x)
  of abs:      (if x > 0.0'f32: 1.0'f32 elif x < 0.0'f32: -1.0'f32 else: 0.0'f32)

proc rand_activation(): Activation {.inline.} =
  Activation(rand(Activation.high.ord))

proc rand_aggregation*(): Aggregation {.inline.} =
  Aggregation(rand(Aggregation.high.ord))

# core types

type
  NumNodesInfo = tuple
    num_inputs: int
    num_outputs: int
    num_nodes: int

  FlatEdge* = object
    weight*: float32
    from_node_id*: int32

  FlatNodeUpdate* = object
    bias*: float32
    to_node_id*: int32
    edge_start*: int32
    edge_len*: int32
    activation*: Activation
    aggregation*: Aggregation

  ExecTrace* = ref object
    node_info*: NumNodesInfo
    flat_nodes*: seq[FlatNodeUpdate]
    flat_edges*: seq[FlatEdge]
    flat_edge_meta_indices*: seq[int32]
    input_activations*: seq[Activation]
    all_inputs_identity*: bool
    all_sum_aggregation*: bool

  NodeType = enum
    input, output, hidden

  Node = object
    id: int
    topology_id: int
    `type`: NodeType = hidden

  Edge = object
    id: int
    topology_id: int
    from_node_id: int
    to_node_id: int

  MetaNode* = object
    topology_id*: int
    node_id*: int
    bias*: float32 = 0.0
    disabled*: bool
    can_disable*: bool
    can_change_activation*: bool = true
    activation*: Activation = tanh
    can_change_aggregation*: bool = true
    aggregation*: Aggregation = sum
    frozen*: bool = false

  MetaEdge* = object
    topology_id*: int
    edge_id*: int
    local_from_node_id*: int
    local_to_node_id*: int
    weight*: float32
    can_disable*: bool = true
    disabled*: bool
    frozen*: bool = false

  NeuralNetwork* = ref object
    id*: int
    topology_id*: int
    num_inputs*: int
    num_outputs*: int
    num_hiddens*: seq[int] = @[]
    meta_nodes*: seq[MetaNode] = @[]
    meta_edges*: seq[MetaEdge] = @[]
    cached_exec_trace*: Option[ExecTrace]
    mutation_step_size*: float32 = 0.1

  # hyperparams

  SelectionHyperParams* = object
    use_fuss*: bool = false
    fuss_eps*: float = 1e-5
    frac_natural_selected*: float = 0.5
    tournament_size*: int = 3

  CrossoverHyperParams* = object
    prob_child_disabled_given_parent_cond*: float = 0.75
    prob_remove_disabled_node*: float = 0.01
    prob_inherit_all_excess_genes*: float = 1.0

  MutationHyperParams* = object
    use_self_adaptive_mutation*: bool = false
    min_mutation_step_size*: float = 0.001
    max_mutation_step_size*: float = 0.1
    mutate_prob*: float = 0.95
    use_fast_ga*: bool = false
    fast_ga_beta*: float = 1.5
    add_novel_edge_prob*: float = 5e-3
    toggle_meta_edge_prob*: float = 0.05
    add_remove_node_prob*: float = 1e-5
    change_activation_prob*: float = 0.001
    change_aggregation_prob*: float = 0.001
    change_edge_weight_prob*: float = 0.5
    replace_edge_weight_prob*: float = 0.1
    change_node_bias_prob*: float = 0.1
    replace_node_bias_prob*: float = 0.1
    grow_edge_prob*: float = 5e-4
    grow_node_prob*: float = 1e-5
    perturb_weight_strength*: float = 0.1
    perturb_bias_strength*: float = 0.1
    num_preserve_elites*: int = 0
    max_weight_magnitude*: float = 30.0

  Topology* = ref object
    id*: int

    nodes*: seq[Node] = @[] # always ordered [inputs] [outputs] [hiddens]
    edges*: seq[Edge] = @[]

    conn_index*: Table[(int, int), int]
    edge_splits*: Table[int, (int, int, int)]

    num_inputs*: int
    num_outputs*: int
    num_hiddens*: seq[int] = @[]
    num_initial_edges*: int

    nn_id*: int = 0
    node_innovation_id*: Atomic[int]
    edge_innovation_id*: Atomic[int]

    num_islands*: int = 1
    pop_size*: int = 0
    curr_pop_size*: int = 0
    population*: seq[NeuralNetwork] = @[]

    selection_hyper_params*: SelectionHyperParams
    crossover_hyper_params*: CrossoverHyperParams
    mutation_hyper_params*: MutationHyperParams

  ParentAndFitness* = tuple
    index: int
    fitness: float32

  Couple* = tuple
    parent1: ParentAndFitness
    parent2: ParentAndFitness

  Couples* = seq[Couple]

  TopologyInfo* = object
    total_innovated_nodes*: int
    total_innovated_edges*: int

# globals

const
  node_unvisited = 0'u8
  node_visiting = 1'u8
  node_done = 2'u8
  node_disabled = 3'u8

var topologies* = init_table[int, Topology]()
var topology_id: Atomic[int]

# forward declarations

proc set_population_exec_trace*(top_id: int)
proc clone*(nn: NeuralNetwork): NeuralNetwork

# introspection & json

proc skip_hook*(T: typedesc[NeuralNetwork], key: static string): bool =
  key in ["cached_exec_trace"]

proc skip_hook*(T: typedesc[Topology], key: static string): bool =
  key in ["conn_index", "node_innovation_id", "edge_innovation_id"]

proc get_topology_info*(top_id: int): TopologyInfo {.exportpy.} =
  let top = topologies[top_id]
  result.total_innovated_nodes = top.node_innovation_id.load
  result.total_innovated_edges = top.edge_innovation_id.load

proc get_population_complexities*(top_id: int): seq[float32] {.exportpy.} =
  let top = topologies[top_id]
  result = new_seq_of_cap[float32](top.population.len)

  for nn in top.population:
    var complexity = 0
    for node in nn.meta_nodes:
      if not node.disabled: inc complexity
    for edge in nn.meta_edges:
      if not edge.disabled: inc complexity
    result.add(complexity.float32)

proc get_population_json*(top_id: int): string {.exportpy.} =
  let top = topologies[top_id]
  $(top.nodes, top.edges, top.population).to_json()

proc save_json_to_file*(top_id: int, filepath: string) {.exportpy.} =
  let contents = get_population_json(top_id)
  let (dir, _, _) = split_file(filepath)
  if dir.len > 0 and not dir_exists(dir):
    create_dir(dir)
  write_file(filepath, contents.parse_json().pretty())

# Clune, Mouret, Lipson (2013) connection cost & modularity
# optimal node placement (Chklovskii 2004) minimizes sum of squared connection lengths

type
  NodeLayout = object
    x: seq[float32]
    y: seq[float32]
    degree: seq[int]
    start: seq[int]
    cursor: seq[int]
    adjacency: seq[int]
    edges: seq[(int, int)]

var scratch_layout {.threadvar.}: NodeLayout

proc spread_coord(i, n: int): float32 {.inline.} =
  if n > 1: -1.0'f32 + 2.0'f32 * float32(i) / float32(n - 1) else: 0.0'f32

proc layout_nodes(
  top: Topology,
  nn: NeuralNetwork,
  num_iters: int = 20
): int =
  {.push checks: off.}
  let num_nodes = nn.meta_nodes.len
  if num_nodes == 0: return 0

  let num_inputs = top.num_inputs
  let num_outputs = top.num_outputs
  let hidden_start = num_inputs + num_outputs

  scratch_layout.x.ensure_len(num_nodes)
  scratch_layout.y.ensure_len(num_nodes)
  scratch_layout.degree.ensure_len(num_nodes)
  scratch_layout.start.ensure_len(num_nodes + 1)
  scratch_layout.cursor.ensure_len(num_nodes)

  let x = scratch_layout.x.raw_ptr
  let y = scratch_layout.y.raw_ptr
  let degree = scratch_layout.degree.raw_ptr
  let start = scratch_layout.start.raw_ptr
  let cursor = scratch_layout.cursor.raw_ptr

  # inputs on bottom row, outputs on top row, hiddens in between

  for i in 0 ..< num_inputs:
    x[i] = spread_coord(i, num_inputs)
    y[i] = 0.0'f32

  for o in 0 ..< num_outputs:
    let i = num_inputs + o
    if i < num_nodes:
      x[i] = spread_coord(o, num_outputs)
      y[i] = 1.0'f32

  for i in hidden_start ..< num_nodes:
    x[i] = 0.0'f32
    y[i] = 0.5'f32

  zero_mem(degree, num_nodes * sizeof(int))
  scratch_layout.edges.ensure_len(nn.meta_edges.len)

  let edges = scratch_layout.edges.raw_ptr

  var num_edges = 0
  for edge in nn.meta_edges:
    if edge.disabled: continue
    let from_id = edge.local_from_node_id
    let to_id = edge.local_to_node_id
    if from_id < 0 or from_id >= num_nodes or to_id < 0 or to_id >= num_nodes: continue
    if nn.meta_nodes[from_id].disabled or nn.meta_nodes[to_id].disabled: continue

    inc degree[from_id]
    inc degree[to_id]
    edges[num_edges] = (from_id, to_id)
    inc num_edges

  if hidden_start < num_nodes and num_edges > 0:
    var offset = 0
    for i in hidden_start ..< num_nodes:
      start[i] = offset
      cursor[i] = offset
      offset += degree[i]
    start[num_nodes] = offset

    if offset > 0:
      scratch_layout.adjacency.ensure_len(offset)
      let adjacency = scratch_layout.adjacency.raw_ptr

      for i in 0 ..< num_edges:
        let (from_id, to_id) = edges[i]
        if from_id >= hidden_start:
          adjacency[cursor[from_id]] = to_id
          inc cursor[from_id]
        if to_id >= hidden_start:
          adjacency[cursor[to_id]] = from_id
          inc cursor[to_id]

      # laplace relaxation towards the barycenter of each hidden's neighbors
      for _ in 0 ..< num_iters:
        for i in hidden_start ..< num_nodes:
          let first = start[i]
          let last = start[i + 1]
          if first == last: continue

          var sum_x, sum_y: float32
          for k in first ..< last:
            let neighbor = adjacency[k]
            sum_x += x[neighbor]
            sum_y += y[neighbor]

          let scale = 1.0'f32 / float32(last - first)
          x[i] = sum_x * scale
          y[i] = sum_y * scale

  return num_edges
  {.pop.}

proc get_population_connection_costs*(
  top_id: int,
  squared: bool = true
): seq[float32] {.exportpy.} =
  {.push checks: off.}
  let top = topologies[top_id]
  result = new_seq_of_cap[float32](top.population.len)

  for nn in top.population:
    let num_edges = top.layout_nodes(nn)
    let x = scratch_layout.x.raw_ptr
    let y = scratch_layout.y.raw_ptr
    let edges = scratch_layout.edges.raw_ptr

    var cost = 0.0'f32
    for i in 0 ..< num_edges:
      let (from_id, to_id) = edges[i]
      let dx = x[from_id] - x[to_id]
      let dy = y[from_id] - y[to_id]
      let dist_sq = dx * dx + dy * dy
      cost += (if squared: dist_sq else: sqrt(dist_sq))

    result.add(cost)
  {.pop.}

proc get_population_modularity_q*(top_id: int): seq[float32] {.exportpy.} =
  {.push checks: off.}
  let top = topologies[top_id]
  result = new_seq_of_cap[float32](top.population.len)

  for nn in top.population:
    let num_edges = top.layout_nodes(nn)
    if num_edges == 0:
      result.add(0.0'f32)
      continue

    let x = scratch_layout.x.raw_ptr
    let degree = scratch_layout.degree.raw_ptr
    let edges = scratch_layout.edges.raw_ptr
    let total_edges = num_edges.float32

    var left_edges, right_edges: float32
    var left_degree, right_degree: float32

    for i in 0 ..< nn.meta_nodes.len:
      if x[i] < 0.0'f32:
        left_degree += degree[i].float32
      else:
        right_degree += degree[i].float32

    for i in 0 ..< num_edges:
      let (from_id, to_id) = edges[i]
      if x[from_id] < 0.0'f32 and x[to_id] < 0.0'f32:
        left_edges += 1.0'f32
      elif x[from_id] >= 0.0'f32 and x[to_id] >= 0.0'f32:
        right_edges += 1.0'f32

    let norm = 2.0'f32 * total_edges
    let left_q = left_edges / total_edges - (left_degree / norm) * (left_degree / norm)
    let right_q = right_edges / total_edges - (right_degree / norm) * (right_degree / norm)
    result.add(left_q + right_q)
  {.pop.}

# topology construction

proc add_node(top: Topology, node_type: NodeType = hidden): int =
  let node = Node(
    id: top.node_innovation_id.fetch_add(1),
    topology_id: top.id,
    `type`: node_type
  )
  top.nodes.add(node)
  node.id

proc add_node*(top_id: int): int {.exportpy.} =
  add_node(topologies[top_id], NodeType.hidden)

proc add_edge(top: Topology, from_node_id, to_node_id: int): int =
  let max_node_id = top.nodes.len
  assert 0 <= from_node_id and from_node_id < max_node_id
  assert 0 <= to_node_id and to_node_id < max_node_id

  let edge = Edge(
    id: top.edge_innovation_id.fetch_add(1),
    topology_id: top.id,
    from_node_id: from_node_id,
    to_node_id: to_node_id
  )
  top.edges.add(edge)
  top.conn_index[(from_node_id, to_node_id)] = edge.id
  edge.id

proc add_edge*(top_id, from_node_id, to_node_id: int): int {.exportpy.} =
  add_edge(topologies[top_id], from_node_id, to_node_id)

proc add_topology*(
  num_inputs: int,
  num_outputs: int,
  num_hiddens: seq[int],
  mutation_hyper_params: MutationHyperParams = MutationHyperParams(),
  crossover_hyper_params: CrossoverHyperParams = CrossoverHyperParams(),
  selection_hyper_params: SelectionHyperParams = SelectionHyperParams(),
  num_islands: int = 1,
  num_recurrent: int = 0
): int {.exportpy.} =
  assert num_inputs > 0 and num_outputs > 0
  assert num_islands >= 1 and num_recurrent >= 0

  let total_inputs = num_inputs + num_recurrent
  let total_outputs = num_outputs + num_recurrent

  let topology = Topology(
    id: topology_id.fetch_add(1),
    num_inputs: total_inputs,
    num_outputs: total_outputs,
    num_hiddens: num_hiddens,
    num_initial_edges: num_inputs * num_outputs,
    mutation_hyper_params: mutation_hyper_params,
    crossover_hyper_params: crossover_hyper_params,
    selection_hyper_params: selection_hyper_params,
    num_islands: num_islands,
    conn_index: init_table[(int, int), int](),
    edge_splits: init_table[int, (int, int, int)]()
  )

  topologies[topology.id] = topology

  for _ in 0 ..< total_inputs:
    discard add_node(topology, NodeType.input)

  for _ in 0 ..< total_outputs:
    discard add_node(topology, NodeType.output)

  # only connect original inputs to original outputs; recurrent nodes wire up through evolution

  let orig_inputs = (0 ..< num_inputs).to_seq
  let orig_outputs = (total_inputs ..< total_inputs + num_outputs).to_seq

  for input_id in orig_inputs:
    for output_id in orig_outputs:
      discard add_edge(topology, input_id, output_id)

  # initial hidden layers

  var hidden_layers: seq[seq[int]] = @[]
  for layer_width in num_hiddens:
    var layer_ids = new_seq_of_cap[int](layer_width)
    for _ in 0 ..< layer_width:
      layer_ids.add(add_node(topology, NodeType.hidden))
    hidden_layers.add(layer_ids)

  if hidden_layers.len > 0:
    let all_layers = @[orig_inputs] & hidden_layers & @[orig_outputs]
    for l in 0 ..< all_layers.len - 1:
      for from_id in all_layers[l]:
        for to_id in all_layers[l + 1]:
          discard add_edge(topology, from_id, to_id)

  topology.id

proc remove_topology*(topology_id: int) {.exportpy.} =
  topologies.del(topology_id)

# population initialization & cloning

proc init_nn(top: Topology, nn_id: int, sparsity: float32 = 0.05) =
  {.push checks: off.}
  let total_nodes = top.nodes.len
  let total_edges = top.edges.len
  let io_end = top.num_inputs + top.num_outputs

  let nn = NeuralNetwork(
    id: nn_id,
    topology_id: top.id,
    num_inputs: top.num_inputs,
    num_outputs: top.num_outputs,
    num_hiddens: top.num_hiddens,
    meta_nodes: new_seq[MetaNode](total_nodes),
    meta_edges: new_seq[MetaEdge](total_edges),
    mutation_step_size: top.mutation_hyper_params.perturb_weight_strength.float32
  )

  for i in 0 ..< io_end:
    nn.meta_nodes[i] = MetaNode(
      topology_id: top.id,
      node_id: top.nodes[i].id,
      disabled: false,
      can_disable: false,
      can_change_activation: false,
      activation: identity,
      can_change_aggregation: false,
      aggregation: sum
    )

  for i in io_end ..< total_nodes:
    nn.meta_nodes[i] = MetaNode(
      topology_id: top.id,
      node_id: top.nodes[i].id,
      bias: random_normal(),
      disabled: satisfy_prob(sparsity),
      can_disable: true,
      can_change_activation: true,
      activation: if coin_flip(): relu else: sigmoid,
      can_change_aggregation: true,
      aggregation: sum
    )

  for i in 0 ..< top.num_initial_edges:
    let edge = top.edges[i]
    nn.meta_edges[i] = MetaEdge(
      topology_id: top.id,
      edge_id: edge.id,
      local_from_node_id: edge.from_node_id,
      local_to_node_id: edge.to_node_id,
      weight: random_normal(),
      can_disable: coin_flip(),
      disabled: false
    )

  for i in top.num_initial_edges ..< total_edges:
    let edge = top.edges[i]
    nn.meta_edges[i] = MetaEdge(
      topology_id: top.id,
      edge_id: edge.id,
      local_from_node_id: edge.from_node_id,
      local_to_node_id: edge.to_node_id,
      weight: random_normal(),
      can_disable: true,
      disabled: satisfy_prob(sparsity)
    )

  top.population[nn_id] = nn
  {.pop.}

proc init_population*(top_id: int, pop_size: int) {.exportpy.} =
  assert pop_size > 0
  let top = topologies[top_id]
  assert top.pop_size == 0

  top.pop_size = pop_size
  top.curr_pop_size = pop_size
  top.population = new_seq[NeuralNetwork](pop_size)

  for nn_id in 0 ..< pop_size:
    init_nn(top, nn_id)

  set_population_exec_trace(top_id)

proc clone_exec_trace(et: ExecTrace): ExecTrace {.inline.} =
  ExecTrace(
    node_info: et.node_info,
    flat_nodes: et.flat_nodes,
    flat_edges: et.flat_edges,
    flat_edge_meta_indices: et.flat_edge_meta_indices,
    input_activations: et.input_activations,
    all_inputs_identity: et.all_inputs_identity,
    all_sum_aggregation: et.all_sum_aggregation
  )

proc clone*(nn: NeuralNetwork): NeuralNetwork =
  let cloned_trace =
    if nn.cached_exec_trace.is_some: some(clone_exec_trace(nn.cached_exec_trace.get))
    else: none(ExecTrace)

  NeuralNetwork(
    id: nn.id,
    topology_id: nn.topology_id,
    num_inputs: nn.num_inputs,
    num_outputs: nn.num_outputs,
    num_hiddens: nn.num_hiddens,
    meta_nodes: nn.meta_nodes,
    meta_edges: nn.meta_edges,
    cached_exec_trace: cloned_trace,
    mutation_step_size: nn.mutation_step_size
  )

proc clone_nn*(top_id: int, nn_id: int): NeuralNetwork {.exportpy.} =
  topologies[top_id].population[nn_id].clone()

proc set_nn*(top_id: int, nn_id: int, nn: NeuralNetwork) {.exportpy.} =
  topologies[top_id].population[nn_id] = nn

proc clone_nn_obj*(nn: NeuralNetwork): NeuralNetwork {.exportpy.} =
  nn.clone()

# batch-vector reference evaluation (no external tensor dependency)

proc aggregate_batch(
  aggregation: Aggregation,
  bias: float32,
  weights: openArray[float32],
  sources: openArray[seq[float32]],
  batch_len: int
): seq[float32] =
  result = new_seq[float32](batch_len)
  let n_edges = weights.len

  if n_edges == 0:
    for b in 0 ..< batch_len:
      result[b] = bias
    return

  case aggregation
  of sum:
    for b in 0 ..< batch_len:
      var acc = bias
      for k in 0 ..< n_edges:
        acc += weights[k] * sources[k][b]
      result[b] = acc
  of product:
    for b in 0 ..< batch_len:
      var acc = 1.0'f32
      for k in 0 ..< n_edges:
        acc *= weights[k] * sources[k][b]
      result[b] = acc + bias
  of max:
    for b in 0 ..< batch_len:
      var acc = weights[0] * sources[0][b]
      for k in 1 ..< n_edges:
        acc = max(acc, weights[k] * sources[k][b])
      result[b] = acc + bias
  of min:
    for b in 0 ..< batch_len:
      var acc = weights[0] * sources[0][b]
      for k in 1 ..< n_edges:
        acc = min(acc, weights[k] * sources[k][b])
      result[b] = acc + bias
  of mean:
    let inv_n = 1.0'f32 / float32(n_edges)
    for b in 0 ..< batch_len:
      var acc = 0.0'f32
      for k in 0 ..< n_edges:
        acc += weights[k] * sources[k][b]
      result[b] = acc * inv_n + bias

proc activate_batch(act: Activation, vals: var seq[float32]) {.inline.} =
  if act == identity: return
  for v in vals.mitems:
    v = activate(act, v)

proc evaluate_nn*(
  top_id: int,
  nn_id: int,
  seq_inputs: seq[seq[float32]]
): seq[seq[float32]] {.exportpy.} =
  let top = topologies[top_id]
  let nn = top.population[nn_id]
  assert top.num_inputs == seq_inputs.len

  let batch_len = seq_inputs[0].len
  let num_nodes = nn.meta_nodes.len

  var visited = new_seq[bool](num_nodes)
  var finished = new_seq[bool](num_nodes)
  var values = new_seq[seq[float32]](num_nodes)

  for i in 0 ..< nn.num_inputs:
    finished[i] = true
    values[i] = seq_inputs[i]
    activate_batch(nn.meta_nodes[i].activation, values[i])

  proc compute_node_value(index: int): seq[float32] =
    if finished[index]:
      return values[index]

    let meta_node = nn.meta_nodes[index]
    if meta_node.disabled:
      values[index] = new_seq[float32](batch_len)
      finished[index] = true
      return values[index]

    visited[index] = true

    var weights: seq[float32] = @[]
    var sources: seq[seq[float32]] = @[]

    for meta_edge in nn.meta_edges:
      if meta_edge.disabled or meta_edge.local_to_node_id != index:
        continue
      let from_id = meta_edge.local_from_node_id
      if visited[from_id] or nn.meta_nodes[from_id].disabled:
        continue
      weights.add(meta_edge.weight)
      sources.add(compute_node_value(from_id))

    visited[index] = false

    var node_val = aggregate_batch(meta_node.aggregation, meta_node.bias, weights, sources, batch_len)
    activate_batch(meta_node.activation, node_val)

    values[index] = node_val
    finished[index] = true
    node_val

  result = new_seq[seq[float32]](nn.num_outputs)
  for i in 0 ..< nn.num_outputs:
    result[i] = compute_node_value(nn.num_inputs + i)

# cached execution trace

type
  TraceScratch = object
    in_count: seq[int]
    in_start: seq[int]
    in_cursor: seq[int]
    edges: seq[FlatEdge]
    meta_indices: seq[int32]
    state: seq[uint8]
    dfs_node: seq[int]
    dfs_k: seq[int]

var scratch_trace {.threadvar.}: TraceScratch

proc evaluate_nn_exec_trace(top: Topology, nn_id: int): ExecTrace =
  {.push checks: off.}
  let nn = top.population[nn_id]
  let num_nodes = nn.meta_nodes.len
  let num_inputs = top.num_inputs
  let num_outputs = top.num_outputs

  var all_inputs_identity = true
  for i in 0 ..< num_inputs:
    if nn.meta_nodes[i].activation != Activation.identity:
      all_inputs_identity = false
      break

  var input_activations: seq[Activation]
  if not all_inputs_identity:
    input_activations = new_seq[Activation](num_inputs)
    for i in 0 ..< num_inputs:
      input_activations[i] = nn.meta_nodes[i].activation

  let sc = addr scratch_trace
  sc.in_count.ensure_len(num_nodes)
  sc.in_start.ensure_len(num_nodes + 1)
  sc.in_cursor.ensure_len(num_nodes)
  sc.state.ensure_len(num_nodes)
  sc.dfs_node.ensure_len(num_nodes)
  sc.dfs_k.ensure_len(num_nodes)

  let in_count = sc.in_count.raw_ptr
  let in_start = sc.in_start.raw_ptr
  let in_cursor = sc.in_cursor.raw_ptr
  let state = sc.state.raw_ptr
  let dfs_node = sc.dfs_node.raw_ptr
  let dfs_k = sc.dfs_k.raw_ptr
  let meta_nodes = nn.meta_nodes.raw_ptr
  let meta_edges = nn.meta_edges.raw_ptr
  let num_meta_edges = nn.meta_edges.len

  zero_mem(in_count, num_nodes * sizeof(int))

  for i in 0 ..< num_nodes:
    state[i] = if meta_nodes[i].disabled: node_disabled else: node_unvisited

  var active_edge_count = 0
  for i in 0 ..< num_meta_edges:
    let edge = meta_edges[i]
    if edge.disabled: continue
    if state[edge.local_from_node_id] == node_disabled or state[edge.local_to_node_id] == node_disabled: continue
    inc in_count[edge.local_to_node_id]
    inc active_edge_count

  var offset = 0
  for i in 0 ..< num_nodes:
    in_start[i] = offset
    in_cursor[i] = offset
    offset += in_count[i]
  in_start[num_nodes] = offset

  sc.edges.ensure_len(active_edge_count)
  sc.meta_indices.ensure_len(active_edge_count)
  let trace_edges = sc.edges.raw_ptr
  let trace_meta = sc.meta_indices.raw_ptr

  for i in 0 ..< num_meta_edges:
    let edge = meta_edges[i]
    if edge.disabled: continue
    if state[edge.local_from_node_id] == node_disabled or state[edge.local_to_node_id] == node_disabled: continue

    let pos = in_cursor[edge.local_to_node_id]
    in_cursor[edge.local_to_node_id] = pos + 1
    trace_edges[pos] = FlatEdge(
      weight: edge.weight,
      from_node_id: edge.local_from_node_id.int32
    )
    trace_meta[pos] = i.int32

  for i in 0 ..< num_inputs:
    state[i] = node_done

  var flat_nodes = new_seq_of_cap[FlatNodeUpdate](max(num_nodes - num_inputs, 1))
  var flat_edges = new_seq_uninit[FlatEdge](active_edge_count)
  var flat_edge_meta = new_seq_uninit[int32](active_edge_count)
  let out_edges = flat_edges.raw_ptr
  let out_meta = flat_edge_meta.raw_ptr
  var out_edge_len = 0
  var all_sum_aggregation = true

  # iterative post-order dfs from each output node

  for i in 0 ..< num_outputs:
    let root = num_inputs + i
    let root_state = state[root]
    if root_state == node_done:
      continue
    if root_state == node_disabled:
      state[root] = node_done
      flat_nodes.add(FlatNodeUpdate(
        bias: 0.0'f32,
        to_node_id: root.int32,
        edge_start: out_edge_len.int32,
        edge_len: 0'i32,
        activation: identity,
        aggregation: sum
      ))
      continue

    state[root] = node_visiting
    dfs_node[0] = root
    dfs_k[0] = in_start[root]
    var sp = 1

    while sp > 0:
      let u = dfs_node[sp - 1]
      var k = dfs_k[sp - 1]
      let last = in_start[u + 1]

      while k < last and state[trace_edges[k].from_node_id] != node_unvisited:
        inc k

      if k < last:
        dfs_k[sp - 1] = k + 1
        let child = trace_edges[k].from_node_id.int
        state[child] = node_visiting
        dfs_node[sp] = child
        dfs_k[sp] = in_start[child]
        inc sp
      else:
        dec sp
        let edge_start = out_edge_len
        for j in in_start[u] ..< last:
          let edge = trace_edges[j]
          if state[edge.from_node_id] != node_visiting:
            out_edges[out_edge_len] = edge
            out_meta[out_edge_len] = trace_meta[j]
            inc out_edge_len

        let meta_node = meta_nodes[u]
        if meta_node.aggregation != Aggregation.sum:
          all_sum_aggregation = false

        state[u] = node_done
        flat_nodes.add(FlatNodeUpdate(
          bias: meta_node.bias,
          to_node_id: u.int32,
          edge_start: edge_start.int32,
          edge_len: (out_edge_len - edge_start).int32,
          activation: meta_node.activation,
          aggregation: meta_node.aggregation
        ))

  flat_edges.set_len(out_edge_len)
  flat_edge_meta.set_len(out_edge_len)

  return ExecTrace(
    node_info: (num_inputs, num_outputs, num_nodes),
    flat_nodes: flat_nodes,
    flat_edges: flat_edges,
    flat_edge_meta_indices: flat_edge_meta,
    input_activations: input_activations,
    all_inputs_identity: all_inputs_identity,
    all_sum_aggregation: all_sum_aggregation
  )
  {.pop.}

proc evaluate_nn_exec_trace*(top_id: int, nn_id: int): ExecTrace {.exportpy.} =
  evaluate_nn_exec_trace(topologies[top_id], nn_id)

proc ensure_exec_trace(top: Topology, nn_id: int): ExecTrace {.inline.} =
  let nn = top.population[nn_id]
  if nn.cached_exec_trace.is_none:
    nn.cached_exec_trace = evaluate_nn_exec_trace(top, nn_id).some
  nn.cached_exec_trace.get

proc sync_exec_trace_weights(nn: NeuralNetwork) {.inline.} =
  if nn.cached_exec_trace.is_none:
    return

  {.push checks: off.}
  let trace = nn.cached_exec_trace.get

  for node in trace.flat_nodes.mitems:
    let idx = node.to_node_id.int
    if not nn.meta_nodes[idx].disabled:
      node.bias = nn.meta_nodes[idx].bias

  for i in 0 ..< trace.flat_edges.len:
    let meta_idx = trace.flat_edge_meta_indices[i].int
    if meta_idx >= 0:
      trace.flat_edges[i].weight = nn.meta_edges[meta_idx].weight
  {.pop.}

proc evaluate_nn_with_trace*(
  trace: ExecTrace,
  inputs: seq[seq[float32]]
): seq[seq[float32]] {.gcsafe, exportpy.} =
  let (num_inputs, num_outputs, num_nodes) = trace.node_info
  assert inputs.len == num_inputs
  let batch_len = inputs[0].len

  var values = new_seq[seq[float32]](num_nodes)
  for i in 0 ..< num_inputs:
    values[i] = inputs[i]
    if not trace.all_inputs_identity:
      activate_batch(trace.input_activations[i], values[i])

  for node in trace.flat_nodes:
    let to_id = node.to_node_id.int
    let first = node.edge_start.int
    let n_edges = node.edge_len.int

    var weights = new_seq[float32](n_edges)
    var sources = new_seq[seq[float32]](n_edges)
    for k in 0 ..< n_edges:
      let edge = trace.flat_edges[first + k]
      weights[k] = edge.weight
      sources[k] = values[edge.from_node_id.int]

    values[to_id] = aggregate_batch(node.aggregation, node.bias, weights, sources, batch_len)
    activate_batch(node.activation, values[to_id])

  values[num_inputs ..< num_inputs + num_outputs]

# fast scalar & population forward

proc aggregate_edges(
  aggregation: Aggregation,
  bias: float32,
  edges: ptr UncheckedArray[FlatEdge],
  values: ptr UncheckedArray[float32],
  edge_start, edge_len: int
): float32 {.inline, raises: [].} =
  let stop = edge_start + edge_len

  if likely(aggregation == sum):
    result = bias
    for i in edge_start ..< stop:
      let edge = edges[i]
      result += edge.weight * values[edge.from_node_id]
    return

  if edge_len == 0:
    return bias

  case aggregation
  of sum:
    discard
  of product:
    result = 1.0'f32
    for i in edge_start ..< stop:
      let edge = edges[i]
      result *= edge.weight * values[edge.from_node_id]
    result += bias
  of max:
    result = edges[edge_start].weight * values[edges[edge_start].from_node_id]
    for i in edge_start + 1 ..< stop:
      let edge = edges[i]
      result = max(result, edge.weight * values[edge.from_node_id])
    result += bias
  of min:
    result = edges[edge_start].weight * values[edges[edge_start].from_node_id]
    for i in edge_start + 1 ..< stop:
      let edge = edges[i]
      result = min(result, edge.weight * values[edge.from_node_id])
    result += bias
  of mean:
    result = 0.0'f32
    for i in edge_start ..< stop:
      let edge = edges[i]
      result += edge.weight * values[edge.from_node_id]
    result = result / float32(edge_len) + bias

var scratch_forward_values {.threadvar.}: seq[float32]

proc evaluate_trace_raw(
  trace: ExecTrace,
  inputs: ptr UncheckedArray[float32],
  outputs: ptr UncheckedArray[float32],
  values_buf: var seq[float32]
) {.inline, gcsafe, raises: [].} =
  {.push checks: off.}
  let (num_inputs, num_outputs, num_nodes) = trace.node_info

  values_buf.ensure_len(num_nodes)
  let values = values_buf.raw_ptr

  if likely(trace.all_inputs_identity):
    copy_mem(values, inputs, num_inputs * sizeof(float32))
  else:
    for i in 0 ..< num_inputs:
      values[i] = activate(trace.input_activations[i], inputs[i])

  let nodes = trace.flat_nodes.raw_ptr
  let edges = trace.flat_edges.raw_ptr
  let num_flat_nodes = trace.flat_nodes.len

  if likely(trace.all_sum_aggregation):
    for i in 0 ..< num_flat_nodes:
      let node = nodes[i]
      var acc = node.bias
      let first = node.edge_start.int
      let stop = first + node.edge_len.int
      for j in first ..< stop:
        let edge = edges[j]
        acc += edge.weight * values[edge.from_node_id]
      values[node.to_node_id] = activate(node.activation, acc)
  else:
    for i in 0 ..< num_flat_nodes:
      let node = nodes[i]
      let acc = aggregate_edges(node.aggregation, node.bias, edges, values, node.edge_start.int, node.edge_len.int)
      values[node.to_node_id] = activate(node.activation, acc)

  if num_outputs > 0:
    copy_mem(outputs, values[num_inputs].addr, num_outputs * sizeof(float32))
  {.pop.}

proc evaluate_nn_single*(
  top_id: int,
  nn_id: int,
  inputs: seq[float32],
  use_exec_cache: bool = false
): seq[float32] {.exportpy.} =
  let top = topologies[top_id]
  assert inputs.len == top.num_inputs

  if not use_exec_cache:
    var batched = new_seq[seq[float32]](inputs.len)
    for i, v in inputs:
      batched[i] = @[v]
    let outputs = evaluate_nn(top_id, nn_id, batched)
    result = new_seq[float32](outputs.len)
    for i, o in outputs:
      result[i] = o[0]
    return

  let trace = ensure_exec_trace(top, nn_id)
  result = new_seq[float32](top.num_outputs)
  if top.num_outputs > 0 and inputs.len > 0:
    evaluate_trace_raw(trace, inputs.raw_ptr, result.raw_ptr, scratch_forward_values)

proc evaluate_nn_single_into*(
  top_id: int,
  nn_id: int,
  inputs: PyObject,
  outputs: PyObject
) {.exportpy.} =
  let top = topologies[top_id]
  let trace = ensure_exec_trace(top, nn_id)

  var nd_inputs = init_nd_array[float32](inputs, writable = false)
  var nd_outputs = init_nd_array[float32](outputs, writable = true)
  try:
    assert nd_inputs.len == top.num_inputs
    assert nd_outputs.len == top.num_outputs
    evaluate_trace_raw(trace, nd_inputs.data, nd_outputs.data, scratch_forward_values)
  finally:
    nd_inputs.release()
    nd_outputs.release()

proc set_population_exec_trace*(top_id: int) {.exportpy.} =
  let top = topologies[top_id]
  for nn_id in 0 ..< top.population.len:
    discard ensure_exec_trace(top, nn_id)

proc evaluate_population_chunk(
  population: ptr UncheckedArray[NeuralNetwork],
  first_nn, last_nn: int,
  num_inputs, num_outputs: int,
  data_in, data_out: ptr UncheckedArray[float32]
) {.gcsafe, raises: [].} =
  {.push checks: off.}
  let buf = addr scratch_forward_values
  for nn_id in first_nn ..< last_nn:
    let trace = population[nn_id].cached_exec_trace.get
    let inputs = cast[ptr UncheckedArray[float32]](data_in[nn_id * num_inputs].addr)
    let outputs = cast[ptr UncheckedArray[float32]](data_out[nn_id * num_outputs].addr)
    evaluate_trace_raw(trace, inputs, outputs, buf[])
  {.pop.}

const
  parallel_edge_threshold = 1 shl 16
  max_parallel_chunks = 8

proc evaluate_population*(
  top_id: int,
  inputs: PyObject,
  outputs: PyObject
) {.exportpy.} =
  let top = topologies[top_id]

  var nd_inputs = init_nd_array[float32](inputs, writable = false)
  var nd_outputs = init_nd_array[float32](outputs, writable = true)

  try:
    assert nd_inputs.ndim == 2 and nd_outputs.ndim == 2
    assert nd_inputs.dim0 == top.pop_size and nd_inputs.dim1 == top.num_inputs
    assert nd_outputs.dim0 == top.pop_size and nd_outputs.dim1 == top.num_outputs

    let num_inputs = top.num_inputs
    let num_outputs = top.num_outputs
    let pop_size = top.pop_size

    var total_edges = 0
    for nn_id in 0 ..< pop_size:
      total_edges += ensure_exec_trace(top, nn_id).flat_edges.len

    let population = top.population.raw_ptr

    if total_edges < parallel_edge_threshold or pop_size < 32:
      evaluate_population_chunk(
        population, 0, pop_size, num_inputs, num_outputs,
        nd_inputs.data, nd_outputs.data
      )
    else:
      let num_chunks = min(pop_size, max_parallel_chunks)
      let chunk_size = (pop_size + num_chunks - 1) div num_chunks

      master.await_all:
        for chunk in 0 ..< num_chunks:
          let first_nn = chunk * chunk_size
          let last_nn = min(first_nn + chunk_size, pop_size)
          if first_nn < last_nn:
            master.spawn evaluate_population_chunk(
              population, first_nn, last_nn, num_inputs, num_outputs,
              nd_inputs.data, nd_outputs.data
            )
  finally:
    nd_inputs.release()
    nd_outputs.release()

# backpropagation

type
  BackpropScratch = object
    values: seq[float32]
    pre_activation: seq[float32]
    gradients: seq[float32]
    prefix_products: seq[float32]
    suffix_products: seq[float32]

var scratch_backprop {.threadvar.}: BackpropScratch

proc backprop_nn_single_raw(
  top_id: int,
  nn_id: int,
  inputs: ptr UncheckedArray[float32],
  targets: ptr UncheckedArray[float32],
  learning_rate: float32 = 0.01
) =
  {.push checks: off.}
  let top = topologies[top_id]
  let nn = top.population[nn_id]
  let trace = ensure_exec_trace(top, nn_id)
  let (num_inputs, num_outputs, num_nodes) = trace.node_info

  scratch_backprop.values.ensure_len(num_nodes)
  scratch_backprop.pre_activation.ensure_len(num_nodes)
  scratch_backprop.gradients.ensure_len(num_nodes)

  let values = scratch_backprop.values.raw_ptr
  let pre_activation = scratch_backprop.pre_activation.raw_ptr
  let gradients = scratch_backprop.gradients.raw_ptr

  if num_nodes > 0:
    zero_mem(gradients, num_nodes * sizeof(float32))

  if likely(trace.all_inputs_identity):
    copy_mem(values, inputs, num_inputs * sizeof(float32))
    copy_mem(pre_activation, inputs, num_inputs * sizeof(float32))
  else:
    for i in 0 ..< num_inputs:
      pre_activation[i] = inputs[i]
      values[i] = activate(trace.input_activations[i], inputs[i])

  # forward

  let edges = trace.flat_edges.raw_ptr
  let meta_indices = trace.flat_edge_meta_indices.raw_ptr

  for node in trace.flat_nodes:
    let z = aggregate_edges(node.aggregation, node.bias, edges, values, node.edge_start.int, node.edge_len.int)
    pre_activation[node.to_node_id] = z
    values[node.to_node_id] = activate(node.activation, z)

  # backward

  for i in 0 ..< num_outputs:
    gradients[num_inputs + i] = values[num_inputs + i] - targets[i]

  let max_magnitude = top.mutation_hyper_params.max_weight_magnitude.float32

  for i in countdown(trace.flat_nodes.high, 0):
    let node = trace.flat_nodes[i]
    let to_id = node.to_node_id.int
    if to_id < num_inputs or nn.meta_nodes[to_id].disabled:
      continue

    let upstream = gradients[to_id]
    if upstream == 0.0'f32:
      continue

    let g = upstream * d_activate(node.activation, pre_activation[to_id], values[to_id])
    let edge_start = node.edge_start.int
    let edge_len = node.edge_len.int

    if not nn.meta_nodes[to_id].frozen:
      let bias = clamp_magnitude(node.bias - learning_rate * g, max_magnitude)
      trace.flat_nodes[i].bias = bias
      nn.meta_nodes[to_id].bias = bias

    template update_edge(j: int, factor = 1.0'f32) =
      let edge = edges[j]
      let from_id = edge.from_node_id.int
      let meta_idx = meta_indices[j].int

      gradients[from_id] += g * edge.weight * factor

      if not nn.meta_edges[meta_idx].frozen:
        let weight = clamp_magnitude(edge.weight - learning_rate * g * values[from_id] * factor, max_magnitude)
        edges[j].weight = weight
        nn.meta_edges[meta_idx].weight = weight

    case node.aggregation
    of sum:
      for j in edge_start ..< edge_start + edge_len:
        update_edge(j)
    of mean:
      if edge_len > 0:
        let scale = 1.0'f32 / float32(edge_len)
        for j in edge_start ..< edge_start + edge_len:
          update_edge(j, scale)
    of max, min:
      if edge_len > 0:
        var best_index = edge_start
        var best_value = edges[edge_start].weight * values[edges[edge_start].from_node_id]

        for j in edge_start + 1 ..< edge_start + edge_len:
          let edge = edges[j]
          let value = edge.weight * values[edge.from_node_id]
          if (node.aggregation == max and value > best_value) or (node.aggregation == min and value < best_value):
            best_value = value
            best_index = j

        update_edge(best_index)
    of product:
      if edge_len > 0:
        scratch_backprop.prefix_products.ensure_len(edge_len)
        scratch_backprop.suffix_products.ensure_len(edge_len)

        let prefix = scratch_backprop.prefix_products.raw_ptr
        let suffix = scratch_backprop.suffix_products.raw_ptr

        prefix[0] = 1.0'f32
        for j in 1 ..< edge_len:
          let edge = edges[edge_start + j - 1]
          prefix[j] = prefix[j - 1] * (edge.weight * values[edge.from_node_id])

        suffix[edge_len - 1] = 1.0'f32
        for j in countdown(edge_len - 2, 0):
          let edge = edges[edge_start + j + 1]
          suffix[j] = suffix[j + 1] * (edge.weight * values[edge.from_node_id])

        for j in 0 ..< edge_len:
          update_edge(edge_start + j, prefix[j] * suffix[j])
  {.pop.}

proc backprop_nn_single*(
  top_id: int,
  nn_id: int,
  inputs: seq[float32],
  targets: seq[float32],
  learning_rate: float32 = 0.01
) {.exportpy.} =
  let top = topologies[top_id]
  assert inputs.len == top.num_inputs
  assert targets.len == top.num_outputs
  backprop_nn_single_raw(top_id, nn_id, inputs.raw_ptr, targets.raw_ptr, learning_rate)

proc backprop_nn_single_buf*(
  top_id: int,
  nn_id: int,
  inputs: PyObject,
  targets: PyObject,
  learning_rate: float32 = 0.01
) {.exportpy.} =
  let top = topologies[top_id]

  var nd_inputs = init_nd_array[float32](inputs, writable = false)
  var nd_targets = init_nd_array[float32](targets, writable = false)
  try:
    assert nd_inputs.len == top.num_inputs
    assert nd_targets.len == top.num_outputs
    backprop_nn_single_raw(top_id, nn_id, nd_inputs.data, nd_targets.data, learning_rate)
  finally:
    nd_inputs.release()
    nd_targets.release()

# selection

proc fuss_couples*(fitnesses: seq[float32], num_couples: int, eps = 1e-5'f32): Couples =
  let pop_size = fitnesses.len
  var sorted = new_seq[(float32, int)](pop_size)
  for i, f in fitnesses:
    sorted[i] = (f, i)
  sorted.sort()

  result = new_seq_of_cap[Couple](num_couples)

  if pop_size == 1 or sorted[0][0] == sorted[^1][0]:
    for _ in 0 ..< num_couples:
      let p1 = rand(pop_size - 1)
      let p2 = rand(pop_size - 1)
      result.add(((p1, fitnesses[p1]), (p2, fitnesses[p2])))
    return

  # accumulate cdf in float64 to preserve eps even across wide fitness ranges
  var cdf = new_seq[float](pop_size)
  var total = 0.0
  let eps64 = eps.float
  for i in 0 ..< pop_size:
    let left = (if i == 0: sorted[0][0] else: sorted[i - 1][0]).float
    let right = (if i == pop_size - 1: sorted[^1][0] else: sorted[i + 1][0]).float
    total += (right - left) * 0.5 + eps64
    cdf[i] = total

  for _ in 0 ..< num_couples:
    let p1 = sorted[min(lower_bound(cdf, rand(total)), pop_size - 1)][1]
    let p2 = sorted[min(lower_bound(cdf, rand(total)), pop_size - 1)][1]
    result.add(((p1, fitnesses[p1]), (p2, fitnesses[p2])))

proc tournament*(
  fitnesses: seq[float32],
  num_tournaments: int,
  tournament_size: int
): Couples {.exportpy.} =
  assert num_tournaments > 0
  assert tournament_size >= 2
  let n = fitnesses.len
  assert n >= tournament_size

  result = new_seq_of_cap[Couple](num_tournaments)
  var gene_ids = (0 ..< n).to_seq

  for _ in 0 ..< num_tournaments:
    var
      parent1, parent2 = -1
      fitness1, fitness2 = low(float32)

    # partial fisher-yates, sampling distinct parents without replacement
    for i in 0 ..< tournament_size:
      let j = rand(i ..< n)
      swap(gene_ids[i], gene_ids[j])
      let gene_id = gene_ids[i]
      let gene_fitness = fitnesses[gene_id]

      if parent1 < 0 or gene_fitness > fitness1:
        parent2 = parent1
        fitness2 = fitness1
        parent1 = gene_id
        fitness1 = gene_fitness
      elif parent2 < 0 or gene_fitness > fitness2:
        parent2 = gene_id
        fitness2 = gene_fitness

    result.add(((parent1, fitness1), (parent2, fitness2)))

proc select_and_tournament*(
  top_ids: seq[int],
  fitnesses: seq[float32],
  selection_hyper_params: Option[SelectionHyperParams] = SelectionHyperParams.none
): (seq[int], seq[float32], Couples, seq[int]) {.exportpy.} =
  assert top_ids.len > 0
  let top = topologies[top_ids[0]]

  let num_islands = top.num_islands
  let pop_size = top.population.len
  assert fitnesses.len == pop_size
  assert pop_size mod num_islands == 0
  let island_pop_size = pop_size div num_islands

  let hyper_params = selection_hyper_params.get(top.selection_hyper_params)
  let num_selected_per_island = max(2, (hyper_params.frac_natural_selected * island_pop_size.float).int)
  let tournament_size = min(num_selected_per_island, hyper_params.tournament_size)

  assert tournament_size <= num_selected_per_island
  assert island_pop_size > num_selected_per_island

  let num_tournaments = island_pop_size - num_selected_per_island
  var all_selected_indices = new_seq_of_cap[int](num_selected_per_island * num_islands)
  var all_selected_fitnesses = new_seq_of_cap[float32](num_selected_per_island * num_islands)
  var all_parent_indices = new_seq_of_cap[Couple](num_tournaments * num_islands)
  var all_target_nn_ids = new_seq_of_cap[int](num_tournaments * num_islands)

  var sorted_indices = new_seq[int](island_pop_size)
  var selected_sorted_fitnesses = new_seq[float32](num_selected_per_island)
  var island_pop_buf = new_seq[NeuralNetwork](island_pop_size)

  for island_id in 0 ..< num_islands:
    let offset = island_id * island_pop_size
    for i in 0 ..< island_pop_size:
      sorted_indices[i] = i

    sorted_indices.sort(proc (a, b: int): int =
      cmp(fitnesses[offset + b], fitnesses[offset + a])
    )

    for i in 0 ..< num_selected_per_island:
      let idx = sorted_indices[i]
      let fit = fitnesses[offset + idx]
      selected_sorted_fitnesses[i] = fit
      all_selected_indices.add(offset + idx)
      all_selected_fitnesses.add(fit)

    let parent_indices =
      if hyper_params.use_fuss:
        fuss_couples(selected_sorted_fitnesses, num_tournaments, hyper_params.fuss_eps.float32)
      else:
        tournament(selected_sorted_fitnesses, num_tournaments, tournament_size)

    for i in num_selected_per_island ..< island_pop_size:
      all_target_nn_ids.add(offset + i)

    for couple in parent_indices:
      let ((p1_idx, p1_fit), (p2_idx, p2_fit)) = couple
      all_parent_indices.add(((offset + p1_idx, p1_fit), (offset + p2_idx, p2_fit)))

    for top_id in top_ids:
      let t = topologies[top_id]
      for i in 0 ..< island_pop_size:
        island_pop_buf[i] = t.population[offset + sorted_indices[i]]
      for i in 0 ..< island_pop_size:
        t.population[offset + i] = island_pop_buf[i]
      t.curr_pop_size = num_selected_per_island * num_islands

  (all_selected_indices, all_selected_fitnesses, all_parent_indices, all_target_nn_ids)

# mutation

type
  MutateScratch = object
    active_nodes: seq[int]
    active_edges: seq[int]
    active_from: seq[int]
    active_to: seq[int]
    new_edges: seq[(int, int, int)]

var scratch_mutate {.threadvar.}: MutateScratch

proc mutate_weights*(
  top: Topology,
  nn_id: int,
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none,
  sync_trace: bool = true,
  check_prob: bool = true
): bool {.discardable.} =
  {.push checks: off.}
  let hparams = mutation_hyper_params.get(top.mutation_hyper_params)
  if check_prob and not satisfy_prob(hparams.mutate_prob):
    return false

  var rng = g_rng
  let nn = top.population[nn_id]
  let meta_nodes_len = nn.meta_nodes.len
  let meta_edges_len = nn.meta_edges.len

  var
    weight_step = hparams.perturb_weight_strength.float32
    bias_step = hparams.perturb_bias_strength.float32

  if hparams.use_self_adaptive_mutation:
    var num_active_genes = 0
    for i in 0 ..< meta_nodes_len:
      if not nn.meta_nodes[i].disabled: inc num_active_genes
    for i in 0 ..< meta_edges_len:
      if not nn.meta_edges[i].disabled: inc num_active_genes

    if num_active_genes > 0:
      let tau = 1.0'f32 / sqrt(num_active_genes.float32)
      nn.mutation_step_size *= exp(tau * rng.random_normal())
      nn.mutation_step_size = max(
        min(nn.mutation_step_size, hparams.max_mutation_step_size.float32),
        hparams.min_mutation_step_size.float32
      )

    weight_step = nn.mutation_step_size
    bias_step = nn.mutation_step_size

  let
    replace_bias_prob = hparams.replace_node_bias_prob
    replace_edge_prob = hparams.replace_edge_weight_prob
    max_magnitude = hparams.max_weight_magnitude.float32

  var mutated = false

  template perturb_value(value: var float32, replace_prob: float, perturb_strength: float32) =
    if rng.satisfy_prob(replace_prob):
      value = rng.random_normal()
    else:
      value += rng.random_normal() * perturb_strength
    value = clamp_magnitude(value, max_magnitude)
    mutated = true

  template fast_ga_loop(length: int, beta: float, idx: untyped, body: untyped) =
    if length > 0:
      let rate = rng.sample_power_law(max(length div 2, 1), beta).float / length.float
      var idx = rng.sample_waiting_time(rate) - 1
      while idx < length:
        body
        let step = rng.sample_waiting_time(rate)
        if step >= length - idx: break
        idx += step

  # mutate node biases (input nodes do not use biases)

  if hparams.use_fast_ga:
    if meta_nodes_len > nn.num_inputs:
      fast_ga_loop(meta_nodes_len - nn.num_inputs, hparams.fast_ga_beta, rel_i):
        let idx = nn.num_inputs + rel_i
        if not nn.meta_nodes[idx].disabled and not nn.meta_nodes[idx].frozen:
          perturb_value(nn.meta_nodes[idx].bias, replace_bias_prob, bias_step)

    fast_ga_loop(meta_edges_len, hparams.fast_ga_beta, i):
      if not nn.meta_edges[i].disabled and not nn.meta_edges[i].frozen:
        perturb_value(nn.meta_edges[i].weight, replace_edge_prob, weight_step)
  else:
    geom_loop_rng(rng, nn.num_inputs, meta_nodes_len, hparams.change_node_bias_prob, i):
      if not nn.meta_nodes[i].disabled and not nn.meta_nodes[i].frozen:
        perturb_value(nn.meta_nodes[i].bias, replace_bias_prob, bias_step)

    geom_loop_rng(rng, 0, meta_edges_len, hparams.change_edge_weight_prob, i):
      if not nn.meta_edges[i].disabled and not nn.meta_edges[i].frozen:
        perturb_value(nn.meta_edges[i].weight, replace_edge_prob, weight_step)

  g_rng = rng

  if mutated and sync_trace:
    sync_exec_trace_weights(nn)

  return mutated
  {.pop.}

proc find_local_node_id(nn: NeuralNetwork, global_node_id: int): int {.inline.} =
  for i in 0 ..< nn.meta_nodes.len:
    if nn.meta_nodes[i].node_id == global_node_id:
      return i
  -1

proc find_local_edge_id(nn: NeuralNetwork, global_edge_id: int): int {.inline.} =
  for i in 0 ..< nn.meta_edges.len:
    if nn.meta_edges[i].edge_id == global_edge_id:
      return i
  -1

proc mutate_structure*(
  top: Topology,
  nn_id: int,
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none,
  force: bool = false,
  check_prob: bool = true
): bool {.discardable.} =
  {.push checks: off.}
  let hparams = mutation_hyper_params.get(top.mutation_hyper_params)
  if not force and check_prob and not satisfy_prob(hparams.mutate_prob):
    return false

  let nn = top.population[nn_id]
  let meta_nodes_len = nn.meta_nodes.len
  let meta_edges_len = nn.meta_edges.len
  let hidden_start = nn.num_inputs + nn.num_outputs

  var mutated = false

  # node toggles, activation & aggregation mutations (hidden nodes only)

  var rng = g_rng

  geom_loop_rng(rng, hidden_start, meta_nodes_len, hparams.add_remove_node_prob, i):
    if not nn.meta_nodes[i].frozen and nn.meta_nodes[i].can_disable:
      nn.meta_nodes[i].disabled = not nn.meta_nodes[i].disabled
      mutated = true

  geom_loop_rng(rng, hidden_start, meta_nodes_len, hparams.change_activation_prob, i):
    if not nn.meta_nodes[i].frozen and not nn.meta_nodes[i].disabled and nn.meta_nodes[i].can_change_activation:
      nn.meta_nodes[i].activation = rand_activation()
      mutated = true

  geom_loop_rng(rng, hidden_start, meta_nodes_len, hparams.change_aggregation_prob, i):
    if not nn.meta_nodes[i].frozen and not nn.meta_nodes[i].disabled and nn.meta_nodes[i].can_change_aggregation:
      nn.meta_nodes[i].aggregation = rand_aggregation()
      mutated = true

  # edge enable/disable toggle

  geom_loop_rng(rng, 0, meta_edges_len, hparams.toggle_meta_edge_prob, i):
    if not nn.meta_edges[i].frozen and nn.meta_edges[i].can_disable:
      nn.meta_edges[i].disabled = not nn.meta_edges[i].disabled
      if not nn.meta_edges[i].disabled:
        nn.meta_edges[i].weight = rng.random_normal()
      mutated = true

  g_rng = rng

  template new_hidden_node(global_node_id: int): MetaNode =
    MetaNode(
      topology_id: top.id,
      node_id: global_node_id,
      can_disable: true,
      activation: if coin_flip(): relu else: sigmoid,
      aggregation: sum
    )

  template add_meta_edge(global_edge_id, from_node, to_node: int, w: float32) =
    nn.meta_edges.add(MetaEdge(
      topology_id: top.id,
      edge_id: global_edge_id,
      local_from_node_id: from_node,
      local_to_node_id: to_node,
      weight: w
    ))

  template do_grow_node() =
    scratch_mutate.active_nodes.set_len(0)
    for i in hidden_start ..< nn.meta_nodes.len:
      if not nn.meta_nodes[i].disabled and top.nodes[nn.meta_nodes[i].node_id].`type` == NodeType.hidden:
        scratch_mutate.active_nodes.add(i)

    if scratch_mutate.active_nodes.len > 0:
      let chosen_local = sample(scratch_mutate.active_nodes)
      let new_node_id = add_node(top)
      let new_local_node_id = nn.meta_nodes.len
      nn.meta_nodes.add(new_hidden_node(new_node_id))

      scratch_mutate.new_edges.set_len(0)
      for i in 0 ..< nn.meta_edges.len:
        let meta_edge = nn.meta_edges[i]
        if meta_edge.disabled: continue

        let from_local = meta_edge.local_from_node_id
        let to_local = meta_edge.local_to_node_id

        if to_local == chosen_local:
          let from_global = nn.meta_nodes[from_local].node_id
          let edge_id = add_edge(top, from_global, new_node_id)
          scratch_mutate.new_edges.add((edge_id, from_local, new_local_node_id))
        elif from_local == chosen_local and not nn.meta_nodes[to_local].frozen:
          let to_global = nn.meta_nodes[to_local].node_id
          let edge_id = add_edge(top, new_node_id, to_global)
          scratch_mutate.new_edges.add((edge_id, new_local_node_id, to_local))

      for (edge_id, from_local, to_local) in scratch_mutate.new_edges:
        add_meta_edge(edge_id, from_local, to_local, random_normal())
      mutated = true

  template do_grow_edge() =
    scratch_mutate.active_edges.set_len(0)
    for i in 0 ..< nn.meta_edges.len:
      let e = nn.meta_edges[i]
      if not e.disabled and not e.frozen and not nn.meta_nodes[e.local_to_node_id].frozen:
        scratch_mutate.active_edges.add(i)

    if scratch_mutate.active_edges.len > 0:
      let chosen_edge = sample(scratch_mutate.active_edges)
      nn.meta_edges[chosen_edge].disabled = true

      let meta_edge = nn.meta_edges[chosen_edge]
      let edge = top.edges[meta_edge.edge_id]

      var node_id, first_edge_id, second_edge_id: int
      if top.edge_splits.has_key(meta_edge.edge_id):
        (node_id, first_edge_id, second_edge_id) = top.edge_splits[meta_edge.edge_id]
      else:
        node_id = add_node(top)
        first_edge_id = add_edge(top, edge.from_node_id, node_id)
        second_edge_id = add_edge(top, node_id, edge.to_node_id)
        top.edge_splits[meta_edge.edge_id] = (node_id, first_edge_id, second_edge_id)

      var new_local_node_id = find_local_node_id(nn, node_id)
      if new_local_node_id >= 0:
        if not nn.meta_nodes[new_local_node_id].frozen:
          nn.meta_nodes[new_local_node_id].disabled = false
      else:
        new_local_node_id = nn.meta_nodes.len
        nn.meta_nodes.add(new_hidden_node(node_id))

      let local_first = find_local_edge_id(nn, first_edge_id)
      if local_first >= 0:
        if not nn.meta_edges[local_first].frozen:
          nn.meta_edges[local_first].disabled = false
          nn.meta_edges[local_first].weight = 1.0'f32
      else:
        add_meta_edge(first_edge_id, meta_edge.local_from_node_id, new_local_node_id, 1.0'f32)

      let local_second = find_local_edge_id(nn, second_edge_id)
      if local_second >= 0:
        if not nn.meta_edges[local_second].frozen:
          nn.meta_edges[local_second].disabled = false
          nn.meta_edges[local_second].weight = meta_edge.weight
      else:
        add_meta_edge(second_edge_id, new_local_node_id, meta_edge.local_to_node_id, meta_edge.weight)

      mutated = true

  template do_add_novel_edge() =
    scratch_mutate.active_from.set_len(0)
    scratch_mutate.active_to.set_len(0)

    for i in 0 ..< nn.meta_nodes.len:
      let node = nn.meta_nodes[i]
      if node.disabled: continue
      let node_type = top.nodes[node.node_id].`type`
      if node_type != NodeType.output or node.frozen:
        scratch_mutate.active_from.add(i)
      if node_type != NodeType.input and not node.frozen:
        scratch_mutate.active_to.add(i)

    if scratch_mutate.active_from.len > 0 and scratch_mutate.active_to.len > 0:
      for _ in 0 ..< 16:
        let from_local = sample(scratch_mutate.active_from)
        let to_local = sample(scratch_mutate.active_to)
        if from_local == to_local: continue

        let from_global = nn.meta_nodes[from_local].node_id
        let to_global = nn.meta_nodes[to_local].node_id
        let connection = (from_global, to_global)

        if top.conn_index.has_key(connection):
          let edge_id = top.conn_index[connection]
          let local_edge = find_local_edge_id(nn, edge_id)
          if local_edge < 0:
            add_meta_edge(edge_id, from_local, to_local, random_normal())
            mutated = true
            break
          elif nn.meta_edges[local_edge].disabled and not nn.meta_edges[local_edge].frozen:
            nn.meta_edges[local_edge].disabled = false
            mutated = true
            break
        else:
          let edge_id = add_edge(top, from_global, to_global)
          add_meta_edge(edge_id, from_local, to_local, random_normal())
          mutated = true
          break

  # structural mutations - fired once per individual

  if satisfy_prob(hparams.grow_node_prob):
    do_grow_node()

  if satisfy_prob(hparams.grow_edge_prob):
    do_grow_edge()

  if satisfy_prob(hparams.add_novel_edge_prob):
    do_add_novel_edge()

  if force and not mutated:
    case rand(2)
    of 0:
      do_grow_edge()
      if not mutated: do_add_novel_edge()
      if not mutated: do_grow_node()
    of 1:
      do_add_novel_edge()
      if not mutated: do_grow_edge()
      if not mutated: do_grow_node()
    else:
      do_grow_node()
      if not mutated: do_grow_edge()
      if not mutated: do_add_novel_edge()

  if mutated:
    nn.cached_exec_trace = none(ExecTrace)

  return mutated
  {.pop.}

proc mutate(
  top: Topology,
  nn_id: int,
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.gcsafe.} =
  let hparams = mutation_hyper_params.get(top.mutation_hyper_params)
  if not satisfy_prob(hparams.mutate_prob):
    return

  let weights_mutated = mutate_weights(top, nn_id, mutation_hyper_params, sync_trace = false, check_prob = false)
  let struct_mutated = mutate_structure(top, nn_id, mutation_hyper_params, check_prob = false)
  if weights_mutated and not struct_mutated:
    sync_exec_trace_weights(top.population[nn_id])

proc mutate*(
  top_id: int,
  nn_id: int,
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  mutate(topologies[top_id], nn_id, mutation_hyper_params)

proc mutate_all*(
  all_top_ids: seq[int],
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  for top_id in all_top_ids:
    let top = topologies[top_id]
    let hyper_params = mutation_hyper_params.get(top.mutation_hyper_params)
    let num_islands = top.num_islands
    let island_pop_size = top.population.len div num_islands

    assert hyper_params.num_preserve_elites < island_pop_size
    for i in 0 ..< num_islands:
      let offset = i * island_pop_size
      for nn_id in (offset + hyper_params.num_preserve_elites) ..< (offset + island_pop_size):
        mutate(top, nn_id, mutation_hyper_params)

    set_population_exec_trace(top_id)

proc mutate_selected*(
  all_top_ids: seq[int],
  nn_ids: seq[int],
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  for top_id in all_top_ids:
    let top = topologies[top_id]
    for nn_id in nn_ids:
      mutate(top, nn_id, mutation_hyper_params)
      discard ensure_exec_trace(top, nn_id)

proc mutate_selected_weights*(
  all_top_ids: seq[int],
  nn_ids: seq[int],
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  for top_id in all_top_ids:
    let top = topologies[top_id]
    for nn_id in nn_ids:
      mutate_weights(top, nn_id, mutation_hyper_params)
      discard ensure_exec_trace(top, nn_id)

proc mutate_selected_structural*(
  all_top_ids: seq[int],
  nn_ids: seq[int],
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  for top_id in all_top_ids:
    let top = topologies[top_id]
    for nn_id in nn_ids:
      mutate_structure(top, nn_id, mutation_hyper_params)
      discard ensure_exec_trace(top, nn_id)

proc mutate_selected_structural_forced*(
  all_top_ids: seq[int],
  nn_ids: seq[int],
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  for top_id in all_top_ids:
    let top = topologies[top_id]
    for nn_id in nn_ids:
      mutate_structure(top, nn_id, mutation_hyper_params, force = true)
      discard ensure_exec_trace(top, nn_id)

proc mutate_survivors*(
  all_top_ids: seq[int],
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none,
  selection_hyper_params: Option[SelectionHyperParams] = SelectionHyperParams.none
) {.exportpy.} =
  for top_id in all_top_ids:
    let top = topologies[top_id]
    let mut_hparams = mutation_hyper_params.get(top.mutation_hyper_params)
    let sel_hparams = selection_hyper_params.get(top.selection_hyper_params)
    let num_islands = top.num_islands
    let island_pop_size = top.population.len div num_islands
    let num_selected_per_island = max(2, (sel_hparams.frac_natural_selected * island_pop_size.float).int)

    for i in 0 ..< num_islands:
      let offset = i * island_pop_size
      for nn_id in (offset + mut_hparams.num_preserve_elites) ..< (offset + num_selected_per_island):
        mutate(top, nn_id, mutation_hyper_params)

    set_population_exec_trace(top_id)

# crossover

type
  CrossoverScratch = object
    other_node_index: seq[int]
    child_node_index: seq[int]
    other_edge_index: seq[int]

var scratch_crossover {.threadvar.}: CrossoverScratch

proc ensure_index_table(indices: var seq[int], req_len: int) {.inline.} =
  let old_len = indices.len
  if old_len >= req_len: return
  indices.set_len(req_len)
  for i in old_len ..< req_len:
    indices[i] = -1

proc crossover(
  top: Topology,
  first_parent_nn_id, second_parent_nn_id: int,
  first_parent_fitness, second_parent_fitness: float32,
  crossover_hyper_params: Option[CrossoverHyperParams] = CrossoverHyperParams.none
): NeuralNetwork =
  {.push checks: off.}
  let hparams = crossover_hyper_params.get(top.crossover_hyper_params)
  var rng = g_rng

  let parent1 = top.population[first_parent_nn_id]
  let parent2 = top.population[second_parent_nn_id]

  let p1_fitter =
    if first_parent_fitness > second_parent_fitness: true
    elif second_parent_fitness > first_parent_fitness: false
    else: rng.coin_flip()

  let fitter = if p1_fitter: parent1 else: parent2
  let other = if p1_fitter: parent2 else: parent1

  ensure_index_table(scratch_crossover.other_node_index, top.nodes.len)
  ensure_index_table(scratch_crossover.child_node_index, top.nodes.len)
  ensure_index_table(scratch_crossover.other_edge_index, top.edges.len)

  let other_node_index = scratch_crossover.other_node_index.raw_ptr
  let child_node_index = scratch_crossover.child_node_index.raw_ptr
  let other_edge_index = scratch_crossover.other_edge_index.raw_ptr

  for i in 0 ..< other.meta_nodes.len:
    other_node_index[other.meta_nodes[i].node_id] = i

  for i in 0 ..< other.meta_edges.len:
    other_edge_index[other.meta_edges[i].edge_id] = i

  let inherit_excess = rng.satisfy_prob(hparams.prob_inherit_all_excess_genes)
  let prob_disabled = hparams.prob_child_disabled_given_parent_cond
  let prob_remove = hparams.prob_remove_disabled_node

  var child_nodes = new_seq_of_cap[MetaNode](fitter.meta_nodes.len)
  var child_edges = new_seq_of_cap[MetaEdge](fitter.meta_edges.len)

  # single pass over fitter preserves input/output ordering [0 ..< num_inputs + num_outputs]

  for f_node in fitter.meta_nodes:
    let other_idx = other_node_index[f_node.node_id]
    var node: MetaNode

    if other_idx >= 0:
      let o_node = other.meta_nodes[other_idx]
      node = if rng.coin_flip(): f_node else: o_node
      if not node.frozen and (f_node.disabled or o_node.disabled):
        node.disabled = rng.satisfy_prob(prob_disabled)
    elif inherit_excess:
      node = f_node
    else:
      continue

    if node.disabled and node.can_disable and not node.frozen and rng.satisfy_prob(prob_remove):
      continue

    child_nodes.add(node)

  let nodes_preserved = child_nodes.len == fitter.meta_nodes.len

  if likely(nodes_preserved):
    for f_edge in fitter.meta_edges:
      let other_idx = other_edge_index[f_edge.edge_id]
      var edge: MetaEdge

      if other_idx >= 0:
        let o_edge = other.meta_edges[other_idx]
        edge = if rng.coin_flip(): f_edge else: o_edge
        if not edge.frozen and (f_edge.disabled or o_edge.disabled):
          edge.disabled = rng.satisfy_prob(prob_disabled)
      elif inherit_excess:
        edge = f_edge
      else:
        continue

      edge.local_from_node_id = f_edge.local_from_node_id
      edge.local_to_node_id = f_edge.local_to_node_id
      child_edges.add(edge)
  else:
    for i in 0 ..< child_nodes.len:
      child_node_index[child_nodes[i].node_id] = i

    for f_edge in fitter.meta_edges:
      let other_idx = other_edge_index[f_edge.edge_id]
      var edge: MetaEdge

      if other_idx >= 0:
        let o_edge = other.meta_edges[other_idx]
        edge = if rng.coin_flip(): f_edge else: o_edge
        if not edge.frozen and (f_edge.disabled or o_edge.disabled):
          edge.disabled = rng.satisfy_prob(prob_disabled)
      elif inherit_excess:
        edge = f_edge
      else:
        continue

      let global_edge = top.edges[edge.edge_id]
      let local_from = child_node_index[global_edge.from_node_id]
      let local_to = child_node_index[global_edge.to_node_id]

      if local_from >= 0 and local_to >= 0:
        edge.local_from_node_id = local_from
        edge.local_to_node_id = local_to
        child_edges.add(edge)

    for node in child_nodes:
      child_node_index[node.node_id] = -1

  # reset only touched scratch entries

  for node in other.meta_nodes:
    other_node_index[node.node_id] = -1
  for edge in other.meta_edges:
    other_edge_index[edge.edge_id] = -1

  g_rng = rng

  return NeuralNetwork(
    topology_id: top.id,
    num_inputs: top.num_inputs,
    num_outputs: top.num_outputs,
    num_hiddens: top.num_hiddens,
    meta_nodes: child_nodes,
    meta_edges: child_edges,
    mutation_step_size: fitter.mutation_step_size
  )
  {.pop.}

proc crossover_one_couple_and_add_to_population(
  top: Topology,
  nn_id: int,
  couple: Couple,
  crossover_hyper_params: Option[CrossoverHyperParams] = CrossoverHyperParams.none
) =
  let ((parent1, fitness1), (parent2, fitness2)) = couple
  let child = crossover(top, parent1, parent2, fitness1, fitness2, crossover_hyper_params)
  child.id = nn_id
  top.population[nn_id] = child

proc crossover_one_couple_and_add_to_population*(
  top_id: int,
  nn_id: int,
  couple: Couple,
  crossover_hyper_params: Option[CrossoverHyperParams] = CrossoverHyperParams.none
) {.exportpy.} =
  crossover_one_couple_and_add_to_population(topologies[top_id], nn_id, couple, crossover_hyper_params)

proc crossover_and_add_to_population*(
  top_ids: seq[int],
  couples: seq[Couple],
  target_nn_ids: seq[int] = @[],
  crossover_hyper_params: Option[CrossoverHyperParams] = CrossoverHyperParams.none
) {.exportpy.} =
  for top_id in top_ids:
    let top = topologies[top_id]

    if target_nn_ids.len > 0:
      assert target_nn_ids.len == couples.len
      for i in 0 ..< couples.len:
        crossover_one_couple_and_add_to_population(top, target_nn_ids[i], couples[i], crossover_hyper_params)
    else:
      for i in 0 ..< couples.len:
        let nn_id = top.curr_pop_size + i
        if nn_id < top.pop_size:
          crossover_one_couple_and_add_to_population(top, nn_id, couples[i], crossover_hyper_params)

    top.curr_pop_size = top.pop_size

# freezing & continual learning

proc is_hidden_node(top: Topology, node_id: int): bool {.inline.} =
  node_id >= 0 and node_id < top.nodes.len and top.nodes[node_id].`type` == NodeType.hidden

proc apply_node_frozen(node: var MetaNode, frozen, is_hidden: bool) {.inline.} =
  node.frozen = frozen
  node.can_disable = (not frozen) and is_hidden
  node.can_change_activation = (not frozen) and is_hidden
  node.can_change_aggregation = (not frozen) and is_hidden

proc set_frozen*(
  top_id: int,
  frozen: bool = true,
  except_output_indices: seq[int] = @[]
) {.exportpy.} =
  let top = topologies[top_id]
  var exempt_node_ids = init_hash_set[int]()
  for output_index in except_output_indices:
    assert 0 <= output_index and output_index < top.num_outputs
    exempt_node_ids.incl(top.num_inputs + output_index)

  for nn in top.population:
    for node in nn.meta_nodes.mitems:
      if node.node_id notin exempt_node_ids:
        apply_node_frozen(node, frozen, top.is_hidden_node(node.node_id))

    for edge in nn.meta_edges.mitems:
      if top.edges[edge.edge_id].to_node_id notin exempt_node_ids:
        edge.frozen = frozen
        edge.can_disable = not frozen

proc set_frozen_subset*(
  top_id: int,
  node_ids: seq[int],
  edge_ids: seq[int],
  frozen: bool = true
) {.exportpy.} =
  let top = topologies[top_id]
  let node_set = node_ids.to_hash_set
  let edge_set = edge_ids.to_hash_set

  for nn in top.population:
    for node in nn.meta_nodes.mitems:
      if node.node_id in node_set:
        apply_node_frozen(node, frozen, top.is_hidden_node(node.node_id))

    for edge in nn.meta_edges.mitems:
      if edge.edge_id in edge_set:
        edge.frozen = frozen
        edge.can_disable = not frozen

proc freeze_population*(top_id: int, except_output_indices: seq[int] = @[]) {.exportpy.} =
  set_frozen(top_id, true, except_output_indices)

proc unfreeze_population*(top_id: int) {.exportpy.} =
  set_frozen(top_id, false)

proc freeze_subset*(top_id: int, node_ids: seq[int], edge_ids: seq[int]) {.exportpy.} =
  set_frozen_subset(top_id, node_ids, edge_ids, true)

proc unfreeze_subset*(top_id: int, node_ids: seq[int], edge_ids: seq[int]) {.exportpy.} =
  set_frozen_subset(top_id, node_ids, edge_ids, false)

proc get_frozen_stats*(
  top_id: int
): tuple[frozen_nodes: int, total_nodes: int, frozen_edges: int, total_edges: int] {.exportpy.} =
  let top = topologies[top_id]
  if top.population.len == 0:
    return (0, 0, 0, 0)

  let nn = top.population[0]

  var frozen_nodes = 0
  for node in nn.meta_nodes:
    if node.frozen: inc frozen_nodes

  var frozen_edges = 0
  for edge in nn.meta_edges:
    if edge.frozen: inc frozen_edges

  (frozen_nodes, nn.meta_nodes.len, frozen_edges, nn.meta_edges.len)

# island migration & reset

proc migrate_islands*(
  all_top_ids: seq[int],
  num_migrants: int
) {.exportpy.} =
  if all_top_ids.len == 0 or num_migrants <= 0: return

  let first_top = topologies[all_top_ids[0]]
  let num_islands = first_top.num_islands
  if num_islands <= 1: return

  let island_pop_size = first_top.pop_size div num_islands
  if num_migrants >= island_pop_size: return

  for top_id in all_top_ids:
    let top = topologies[top_id]
    var migrants = new_seq[NeuralNetwork](num_islands * num_migrants)

    for island_id in 0 ..< num_islands:
      let previous_offset = ((island_id + num_islands - 1) mod num_islands) * island_pop_size
      for i in 0 ..< num_migrants:
        migrants[island_id * num_migrants + i] = top.population[previous_offset + i].clone()

    for island_id in 0 ..< num_islands:
      let offset = island_id * island_pop_size
      for i in 0 ..< num_migrants:
        let dst = offset + island_pop_size - 1 - i
        top.population[dst] = migrants[island_id * num_migrants + i]
        top.population[dst].id = dst

    set_population_exec_trace(top_id)

proc reset_top_islands*(
  all_top_ids: seq[int],
  fitnesses: seq[float32],
  num_islands_to_reset: int,
  tournament_size: int,
  selection_hyper_params: Option[SelectionHyperParams] = SelectionHyperParams.none,
  crossover_hyper_params: Option[CrossoverHyperParams] = CrossoverHyperParams.none,
  mutation_hyper_params: Option[MutationHyperParams] = MutationHyperParams.none
) {.exportpy.} =
  if all_top_ids.len == 0: return

  let first_top = topologies[all_top_ids[0]]
  let num_islands = first_top.num_islands
  let num_reset = min(num_islands_to_reset, num_islands - 1)
  if num_islands <= 1 or num_reset <= 0: return

  let pop_size = first_top.pop_size
  let island_pop_size = pop_size div num_islands
  let sel_hparams = selection_hyper_params.get(first_top.selection_hyper_params)
  let num_selected_per_island = max(2, (sel_hparams.frac_natural_selected * island_pop_size.float).int)

  var island_avgs = new_seq_of_cap[(float32, int)](num_islands)
  var sorted_island_fits = new_seq[seq[float32]](num_islands)

  for island_id in 0 ..< num_islands:
    let offset = island_id * island_pop_size
    var island_fits = fitnesses[offset ..< offset + island_pop_size]

    var total = 0.0'f32
    for fitness in island_fits:
      total += fitness

    island_avgs.add((total / island_pop_size.float32, island_id))
    island_fits.sort(order = SortOrder.Descending)
    sorted_island_fits[island_id] = island_fits

  island_avgs.sort()

  var global_survivors = new_seq_of_cap[(int, float32)]((num_islands - num_reset) * num_selected_per_island)
  for k in num_reset ..< num_islands:
    let island_id = island_avgs[k][1]
    let offset = island_id * island_pop_size
    for i in 0 ..< num_selected_per_island:
      global_survivors.add((offset + i, sorted_island_fits[island_id][i]))

  let k_tourney = max(2, min(tournament_size, global_survivors.len))

  for k in 0 ..< num_reset:
    let island_id = island_avgs[k][1]
    let offset = island_id * island_pop_size

    for nn_id in offset ..< offset + island_pop_size:
      var
        parent1, parent2 = -1
        fitness1, fitness2 = low(float32)

      for _ in 0 ..< k_tourney:
        let (index, fitness) = global_survivors[rand(global_survivors.len - 1)]
        if parent1 < 0 or fitness > fitness1:
          parent2 = parent1
          fitness2 = fitness1
          parent1 = index
          fitness1 = fitness
        elif parent2 < 0 or fitness > fitness2:
          parent2 = index
          fitness2 = fitness

      for top_id in all_top_ids:
        let top = topologies[top_id]
        let child = crossover(top, parent1, parent2, fitness1, fitness2, crossover_hyper_params)
        child.id = nn_id
        top.population[nn_id] = child
        mutate(top, nn_id, mutation_hyper_params)
        discard ensure_exec_trace(top, nn_id)

# quick test

when is_main_module:
  let top_id = add_topology(3, 1, @[16, 16, 16])
  init_population(top_id, 10)
  assert topologies[top_id].population.len == 10

  for _ in 0 ..< 100:
    let (_, _, couples, target_nn_ids) = select_and_tournament(
      @[top_id],
      @[1.0'f32, 2.0, 3.0, 5.0, 4.0, 2.0, 3.0, 1.0, 2.0, 3.0]
    )
    crossover_and_add_to_population(@[top_id], couples, target_nn_ids)
    mutate_all(@[top_id])

  save_json_to_file(top_id, "./population.json")
