// Exercise the low-CTA PCIe fetch with mapped sources and mixed cache/staging destinations.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "fetch_blobs_parity: %s\n", cudaGetErrorString(e));
    std::exit(1);
}
}

int main() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 77;
    cudaDeviceProp p{};
    ck(cudaGetDeviceProperties(&p, dev));
    if (p.major != 8 || p.minor != 9 || p.multiProcessorCount != 66) return 77;

    constexpr int stride = 6 * 256;
    constexpr int slots = 5;
    constexpr size_t max_bytes = (9 * stride + 137) * 16;
    constexpr size_t span = 2 * slots * max_bytes + 64;
    uint8_t *host = nullptr, *mapped = nullptr, *dst = nullptr;
    unsigned long long *srcs = nullptr, *redirects = nullptr;
    int32_t* n = nullptr;
    ck(cudaHostAlloc(&host, slots * max_bytes, cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(&mapped, host, 0));
    ck(cudaMalloc(&dst, span));
    ck(cudaMalloc(&srcs, slots * sizeof(*srcs)));
    ck(cudaMalloc(&redirects, slots * sizeof(*redirects)));
    ck(cudaMalloc(&n, sizeof(*n)));
    for (size_t i = 0; i < slots * max_bytes; ++i) host[i] = (uint8_t) ((i * 73 + i / 137) % 251);

    int cases = 0;
    std::vector<uint8_t> got(span), want(span);
    for (int units : {1, 255, 256, stride - 1, stride, stride + 1, 4 * stride - 1, 4 * stride, 4 * stride + 1, 9 * stride + 137}) {
        const size_t bytes = (size_t) units * 16;
        unsigned long long src[slots], alt[slots];
        for (int i = 0; i < slots; ++i) {
            src[i] = (unsigned long long) (mapped + (slots - 1 - i) * bytes);
            alt[i] = i % 2 ? (unsigned long long) (dst + (slots + i) * bytes) : 0;
        }
        ck(cudaMemcpy(srcs, src, sizeof(src), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(redirects, alt, sizeof(alt), cudaMemcpyHostToDevice));
        for (int count : {0, 1, slots - 1, slots}) {
            ck(cudaMemcpy(n, &count, sizeof(count), cudaMemcpyHostToDevice));
            for (bool mixed : {false, true}) {
                ck(cudaMemset(dst, 0xa5, span));
                std::fill(want.begin(), want.end(), 0xa5);
                for (int i = 0; i < count; ++i) {
                    const int to = mixed && alt[i] ? slots + i : i;
                    std::copy_n(host + (slots - 1 - i) * bytes, bytes, want.data() + to * bytes);
                }
                strata::kernels::fetch_blobs(srcs, n, dst, bytes, slots, nullptr, mixed ? redirects : nullptr, 6);
                ck(cudaMemcpy(got.data(), dst, span, cudaMemcpyDeviceToHost));
                if (got != want) {
                    std::fprintf(stderr, "fetch_blobs_parity: units=%d count=%d mixed=%d\n", units, count, int(mixed));
                    return 1;
                }
                ++cases;
            }
        }
    }
    ck(cudaFree(n));
    ck(cudaFree(redirects));
    ck(cudaFree(srcs));
    ck(cudaFree(dst));
    ck(cudaFreeHost(host));
    std::printf("fetch_blobs_parity: %d cases passed\n", cases);
    return 0;
}
