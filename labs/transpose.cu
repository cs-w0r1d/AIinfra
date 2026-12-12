// nvcc -O3 -lineinfo -std=c++17 -arch=native labs/transpose.cu -o /tmp/transpose
// /tmp/transpose [rows cols [repetitions_per_batch]]
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <stdexcept>
#include <vector>

constexpr int TILE = 32;
constexpr int ROWS = 8;  // Threads along y, so each thread handles four elements.
constexpr int WARMUP = 5;
constexpr int BATCHES = 7;
static_assert(TILE % ROWS == 0);

#define CUDA(call) do {                                                    \
    const cudaError_t error = (call);                                      \
    if (error != cudaSuccess) {                                            \
        std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, \
                     cudaGetErrorString(error));                           \
        std::exit(EXIT_FAILURE);                                           \
    }                                                                      \
} while (false)

// Both kernels read a row-major [h,w] array and write a separate [w,h] array.
__global__ void naive(const float *src, float *dst, int h, int w) {
    const int x = blockIdx.x * TILE + threadIdx.x;
    const int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) {
        if (x < w && y + j < h)
            dst[size_t(x) * h + y + j] = src[size_t(y + j) * w + x];
    }
}

template<int PAD>
__global__ void tiled(const float *src, float *dst, int h, int w) {
    __shared__ float tile[TILE][TILE + PAD];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = blockIdx.x * TILE + tx;
    const int y = blockIdx.y * TILE + ty;
    for (int j = 0; j < TILE; j += ROWS) {
        if (x < w && y + j < h)
            tile[ty + j][tx] = src[size_t(y + j) * w + x];
    }
    // Even threads outside the input must reach this block-wide barrier.
    __syncthreads();
    const int out_x = blockIdx.y * TILE + tx;
    const int out_y = blockIdx.x * TILE + ty;
    for (int j = 0; j < TILE; j += ROWS) {
        if (out_x < h && out_y + j < w)
            dst[size_t(out_y + j) * h + out_x] = tile[tx][ty + j];
    }
}

int positive(const char *text, int limit) {
    char *end = nullptr;
    long n = std::strtol(text, &end, 10);
    if (*end || n < 1 || n > limit)
        throw std::invalid_argument("expected a positive integer within limits");
    return static_cast<int>(n);
}

template<class Launch>
void measure(const char *name, Launch launch, float *dst, std::vector<float> &got,
             const std::vector<float> &ref, int reps) {
    const size_t bytes = ref.size() * sizeof(float);
    for (int i = 0; i < WARMUP; ++i) launch();
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    // Poison *after* warm-up so incomplete writes cannot reuse previous data.
    CUDA(cudaMemset(dst, 0xff, bytes));
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    std::array<double, BATCHES> times{};
    for (double &ms : times) {
        CUDA(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) launch();
        CUDA(cudaEventRecord(stop));
        CUDA(cudaGetLastError());
        CUDA(cudaEventSynchronize(stop));
        float elapsed = 0;
        CUDA(cudaEventElapsedTime(&elapsed, start, stop));
        ms = double(elapsed) / reps;
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaMemcpy(got.data(), dst, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            std::fprintf(stderr, "%s failed at output offset %zu: got %.9g expected %.9g\n",
                         name, i, got[i], ref[i]);
            std::exit(EXIT_FAILURE);
        }
    }
    std::sort(times.begin(), times.end());
    const double ms = times[BATCHES / 2];
    if (!(ms > 0)) throw std::runtime_error("timer resolution too low, increase repetitions");
    const double gbps = 2.0 * bytes / (ms * 1e6);
    std::printf("%-12s PASS  median=%.4f ms/op  effective=%.2f GB/s\n",
                name, ms, gbps);
}

int main(int argc, char **argv) try {
    if (argc != 1 && argc != 3 && argc != 4)
        throw std::invalid_argument("usage: transpose [rows cols [repetitions_per_batch]]");
    // Use conservative CUDA grid limits on both axes.
    const int h = argc >= 3 ? positive(argv[1], 65535 * TILE) : 2051;
    const int w = argc >= 3 ? positive(argv[2], 65535 * TILE) : 3073;
    const int reps = argc == 4 ? positive(argv[3], 100000) : 30;
    const size_t count = size_t(h) * w;
    const size_t bytes = count * sizeof(float);
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s  SM %d.%d  L2=%d bytes  rows=%d cols=%d reps=%d\n",
                prop.name, prop.major, prop.minor, prop.l2CacheSize, h, w, reps);
    float *src = nullptr, *dst = nullptr;
    CUDA(cudaMalloc(&src, bytes));
    CUDA(cudaMalloc(&dst, bytes));
    std::vector<float> input(count), ref(count), got(count);
    std::mt19937 rng(42);
    for (float &x : input) x = static_cast<float>(rng() & 0xffffffu);
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c)
            ref[size_t(c) * h + r] = input[size_t(r) * w + c];
    CUDA(cudaMemcpy(src, input.data(), bytes, cudaMemcpyHostToDevice));
    const dim3 block(TILE, ROWS);
    const dim3 grid((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
    measure("naive", [&] { naive<<<grid, block>>>(src, dst, h, w); },
            dst, got, ref, reps);
    measure("shared", [&] { tiled<0><<<grid, block>>>(src, dst, h, w); },
            dst, got, ref, reps);
    measure("padded", [&] { tiled<1><<<grid, block>>>(src, dst, h, w); },
            dst, got, ref, reps);
    CUDA(cudaFree(dst));
    CUDA(cudaFree(src));
    return EXIT_SUCCESS;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return EXIT_FAILURE;
}
