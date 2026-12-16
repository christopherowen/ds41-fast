#include "ds41_config.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::cuda {

// ============================================================================
// ds41_comm_direct4.cu — Safe Direct-4 RoCE Mesh Collectives (Fable-reviewed)
//
// Fixes applied per Claude Fable High's review:
//  1. Split into TWO sequential kernels on the same CUDA stream (graph-safe!):
//       Kernel 1 (`ds41_direct4_publish_and_wait_kernel<<<1, 1>>>`):
//         - Increments device-resident `ctrl->step_seq` (NEVER a frozen by-value arg!)
//         - Publishes `ctrl->rx_seq[self_rank] = target` and `ctrl->tx_seq = target`
//           with `__threadfence_system()` so the pinned Grace CPU proxy sees it.
//         - Spins with wraparound-safe `static_cast<int32_t>(rx - target) < 0`
//           AND a hard timeout (`max_spin_iters`) that sets `ctrl->fault = 1`
//           instead of hanging the GB10 GPU forever on a dead peer!
//       Kernel 2 (`ds41_direct4_reduce_fp32_kernel<<<grid, 256>>>`):
//         - Runs ONLY after Kernel 1 exits, so ALL thread blocks observe complete
//           RDMA peer buffers (fixes the single-block `__syncthreads()` bug!).
//         - Deterministic rank 0 -> 1 -> 2 -> 3 `__fadd_rn` summation (0 ULP!).
// ============================================================================

struct Direct4Slot {
    volatile uint32_t step_seq;   // monotonic counter stored in mapped memory (graph-replay safe!)
    volatile uint32_t tx_seq;     // GPU -> Grace CPU proxy signal
    volatile uint32_t rx_seq[4];  // self + 3 peer RDMA completion seqs
    volatile uint32_t fault;      // nonzero if peer timed out
};

__global__ void ds41_direct4_publish_and_wait_kernel(
    Direct4Slot* __restrict__ ctrl,
    int self_rank,
    uint32_t max_spin_iters // e.g. 20,000,000 (~1s at 50ns nanosleep)
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    uint32_t target = ctrl->step_seq + 1u;
    ctrl->step_seq = target;
    ctrl->rx_seq[self_rank] = target; // self data already local!
    __threadfence_system();
    ctrl->tx_seq = target;            // wake Grace CPU proxy to post 3 direct RDMA_WRITEs
    __threadfence_system();

    uint32_t spins = 0;
    while (static_cast<int32_t>(ctrl->rx_seq[0] - target) < 0 ||
           static_cast<int32_t>(ctrl->rx_seq[1] - target) < 0 ||
           static_cast<int32_t>(ctrl->rx_seq[2] - target) < 0 ||
           static_cast<int32_t>(ctrl->rx_seq[3] - target) < 0) {
        if (++spins >= max_spin_iters) {
            ctrl->fault = 1u;
            __threadfence_system();
            return;
        }
        __nanosleep(50);
    }
    __threadfence_system();
}

__global__ void ds41_direct4_reduce_fp32_kernel(
    const float* __restrict__ peer0,
    const float* __restrict__ peer1,
    const float* __restrict__ peer2,
    const float* __restrict__ peer3,
    float* __restrict__ out,
    const Direct4Slot* __restrict__ ctrl,
    int n_elems
) {
    if (ctrl->fault != 0u) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        float acc = peer0[idx];
        acc = __fadd_rn(acc, peer1[idx]);
        acc = __fadd_rn(acc, peer2[idx]);
        acc = __fadd_rn(acc, peer3[idx]);
        out[idx] = acc;
    }
}

} // namespace ds41::cuda
