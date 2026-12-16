# Porting ds41-fast v0.6 to a switchless four-Spark ring

**Status: proposed port.** Stock v0.6 needs a full RoCE mesh. Four direct cables leave two required pairs unreachable. For a first PR, keep the switched path intact, relay opposite-rank data through a neighbor and run control over a separate management LAN.

> **Reference implementation (`Apache-2.0`):** [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) (`sparknet`) already proves and measures a 4-node switchless cable loop (`oneshot-ring4`, bidirectional host relay across both neighbors: `16.9 µs` @ 10 KiB, `28.0 µs` @ 60 KiB, `94.0 µs` @ 480 KiB, fixed rank-order CUDA-graph-safe reduction over GB10 pinned unified memory). Its architecture matches `ds41-fast`'s `GpuDirectRingProxy` (`src/gpu_direct_ring.cpp`), and its `roce_peer_hcas` per-peer mapping + `sparknet probe` fabric doctor are directly reusable for qualifying a switchless 4-Spark ring before loading weights.

## Cable and address plan

Use four NVIDIA DGX Sparks, two QSFP ports per Spark and four 200G QSFP DAC cables. Connect each right port to the next rank's left port. Assign one RoCE subnet per cable. These RFC 5737 addresses are examples only.

| Link | Subnet | Right endpoint | Left endpoint |
|---|---|---|---|
| 0 ↔ 1 | 192.0.2.0/30 | Rank 0 · 192.0.2.1 | Rank 1 · 192.0.2.2 |
| 1 ↔ 2 | 192.0.2.4/30 | Rank 1 · 192.0.2.5 | Rank 2 · 192.0.2.6 |
| 2 ↔ 3 | 192.0.2.8/30 | Rank 2 · 192.0.2.9 | Rank 3 · 192.0.2.10 |
| 3 ↔ 0 | 192.0.2.12/30 | Rank 3 · 192.0.2.13 | Rank 0 · 192.0.2.14 |

## Where v0.6 needs the switch

1. **Control first.** In `src/ds41_engine.cu`, `ClusterMesh::init` takes `base_port` from `peers[0].port`. In `connect_control_sockets`, workers 1–3 connect to `peers[0].ip` on `base_port + 100 + rank`. Rank 0 checks each `HandshakePacket` before RoCE setup. Even rank 2 needs TCP reachability to rank 0.
2. **Six data connections.** The nested `a < b` loops in `ClusterMesh::init` (lines 1524–1576) visit (0,1), **(0,2)**, (0,3), (1,2), **(1,3)** and (2,3). Rank `a` listens on `base_port + 4*a + b`. Rank `b` connects. In `src/rdma_direct4.cpp`, `DualRailRoceLink::connect` initializes both rails per pair, exchanges queue pair (QP) metadata via `tcp_open` and `tcp_xchg`, and brings up both rails. A failed pair aborts startup before `control_ready_barrier`. Management TCP alone cannot supply the missing RoCE links.

## What already uses a ring

The ring is a GPU work queue. In `include/ds41_gpu_direct_ring.hpp`, `GpuDirectRingControl` holds sequenced slots. `RdmaDirect4MeshT::init` requires all three peer links. `ring_peer_rank(r, k)` returns `r ^ (k + 1)` for slots 0–2, so slot 1 always selects the diagonal.

In `src/gpu_direct_ring.cpp`, `GpuDirectRingProxy::dispatch_slot` dispatches work to these three-peer paths.

| Path | Existing communication |
|---|---|
| `run_rs_f32_ag_bf16_2round` | Exchange FP32 quarters for reduce-scatter (RS), then distribute reduced BF16 quarters for allgather (AG). |
| `run_wormhole_low_m_waves` | One-hop allreduce in waves across all peers. |
| `run_wormhole_high_m_waves`, `run_wormhole_2wave_rsag` | Wave-based RS/AG, still including the opposite rank. |

Switching off direct memory registration (MR) alone leaves three-peer `exchange_round` calls.

## Minimal PR checklist

- [ ] **Configure each edge.** In `scripts/cluster.conf.example` and `scripts/cluster_4x_start.sh`, add an opt-in ring layout. Keep `DS41_PEERS` as four rank-ordered management endpoints in this mode. Add a rank-indexed left/right RoCE address table and pass each rank its own left/right `DS41_VERBS` device:GID pairs. Update `validate_peer_list`, `validate_config`, `mode_summary` and `LAUNCH_SCRIPT` together. The legacy `DS41_PEERS_RAIL1` list is unused by the engine.
- [ ] **Build four links.** In `src/ds41_engine.cu`, keep `parse_peers_csv` for control and extend `parse_verbs_csv` to retain both GID indices. It currently discards the second. In `ClusterMesh::init`, skip `(a ^ b) == 2` before allocating a link. Select the local device, GID and both cable addresses by neighbor. Keep the existing server order, including rank 0 listening on its left port for rank 3. Make `is_healthy` require both neighbors and all expected TCP sockets.
- [ ] **Use one rail per neighbor.** Extend `DualRailConfig` in `include/ds41_rdma.hpp`. In `src/rdma_direct4.cpp`, adapt both allocation paths and the handshake in `DualRailRoceLink::connect`. Update `post_exchange_full_duplex` and `wait_exchange_full_duplex` to accept one rail and suppress striping even when forced. Both currently require `r1_`.
- [ ] **Agree on a host-only transport path.** In `src/ds41_engine.cu`, agree on topology over TCP before pair setup. Bypass `ring_mesh_.init` and direct slab binding in `exchange_and_bind_direct_slabs` consistently across ranks. In `exchange_and_agree_capabilities` and `make_comm_hooks`, disable mesh-only GPU paths including Wormhole and direct-MR W2. Supply neighbor-safe hooks instead of passing a missing diagonal to `make_roce_comm_hooks`. Keep `broadcast_ctrl_packet` and `worker_poll_cmd` on TCP for every rank. Leave the GPU proxy and its three-peer layout unchanged for switched runs.
- [ ] **Relay logical diagonals.** For each opposite-rank exchange, have all ranks exchange with `r ^ 1`, then forward the received bytes to `r ^ 3` using scratch space. The destination is `r ^ 1 ^ 3 = r ^ 2`. Match phases and chunk sizes across ranks, relay lengths before variable payloads and keep empty participants in sync. Preserve source rank, quarter placement, FP32 sum order `(r0 + r1) + (r2 + r3)` and BF16 rounding points. Never reduce in transit.
- [ ] **Cover every host dispatch in `src/ds41_engine.cu`.** Route the following through the relay or a verified neighbor implementation.

  | Operation | Functions to cover |
  |---|---|
  | Allreduce | `hypercube_allreduce_f32` can select `rabenseifner_allreduce_f32`, `direct_2round_allreduce_f32` or `hypercube_allreduce_f32_impl`. Bypass any unported branch. |
  | RS and AG | `reducescatter_f32_to_bf16`, `allgather_bf16`, `allgather_bytes`, `hypercube_allgather_host_small` |
  | Argmax and all-to-all | `hypercube_allreduce_argmax`, `alltoall_bytes`, `exchange_engram_sparse_a2a_268b` |
  | Engram alternatives | `can_compact_engram_roce`, `hypercube_allgather_compact_268b`, `hypercube_gather_disjoint_bf16`, `hypercube_reducescatter_disjoint_bf16` |

## Acceptance checks

1. **CPU** — Add a four-rank simulation that rejects diagonal traffic. Test both relay directions, empty and uneven payloads, chunk boundaries and rank-ordered results against the mesh. Run `make -j8 test-host`.
2. **Hardware** — Check each cable in both directions. Start all four ranks with `scripts/cluster_4x_start.sh`. Confirm four unique RoCE pairs, two neighbors per rank, no diagonal QPs, all three worker handshakes and a completed ready barrier.
3. **Exactness** — Keep `DS41_BATCH_INVARIANT_EXACT=1` as in the example. Run `bench_full_suite.py --mode qualify` on the physical ring. Require **0 ULP** against the switched baseline for identical inputs and **BINV=1** across batch compositions. Attach the topology, commands and comparison results to the PR.
