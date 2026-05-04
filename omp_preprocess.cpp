#include <torch/extension.h>
#include <vector>
#include <omp.h>

/*
 * omp_preprocess.cpp
 *
 * OpenMP CPU-side preprocessing extension.
 * This implements the hybrid MPI + OpenMP parallelism required by the
 * deliverables: MPI handles inter-node domain decomposition; OpenMP
 * parallelises within-node preprocessing across CPU threads.
 *
 * shift_tokens: applies a modular token shift across the entire batch
 *   in parallel via OpenMP.  This models a real preprocessing step
 *   (e.g. byte-pair offset correction) without requiring external data.
 *
 * omp_thread_count: reports how many OpenMP threads are actually running,
 *   which we log to results.csv to track OMP_NUM_THREADS sensitivity.
 */

torch::Tensor shift_tokens(torch::Tensor x, int shift) {
    TORCH_CHECK(x.dim() == 2, "shift_tokens expects a 2-D tensor [B, T]");
    auto y = torch::zeros_like(x);
    auto x_acc = x.accessor<long, 2>();
    auto y_acc = y.accessor<long, 2>();

    const int64_t B = x.size(0);
    const int64_t T = x.size(1);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t i = 0; i < B; i++) {
        for (int64_t j = 0; j < T; j++) {
            y_acc[i][j] = (x_acc[i][j] + shift) % 5000;
        }
    }
    return y;
}

int omp_thread_count() {
    int nthreads = 1;
    #pragma omp parallel
    {
        #pragma omp master
        nthreads = omp_get_num_threads();
    }
    return nthreads;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shift_tokens",    &shift_tokens,    "Shift tokens with OpenMP (B x T → B x T)");
    m.def("omp_thread_count",&omp_thread_count,"Return active OpenMP thread count");
}
