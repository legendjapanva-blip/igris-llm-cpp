#include "engine/cuda/cuda_matrix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace igris::cuda_backend
{
    namespace
    {
        constexpr unsigned int tile_size = 16;

        void check_cuda(cudaError_t result, const char* operation)
        {
            if (result != cudaSuccess)
            {
                throw std::runtime_error(
                    std::string(operation) + ": " +
                    cudaGetErrorString(result)
                );
            }
        }

        std::size_t checked_product(
            std::size_t a,
            std::size_t b
        )
        {
            if (b != 0 &&
                a > std::numeric_limits<std::size_t>::max() / b)
            {
                throw std::length_error("Matrix size overflow");
            }

            return a * b;
        }

        std::size_t tile_count(std::size_t dimension)
        {
            return dimension == 0
                ? 0
                : 1 + (dimension - 1) / tile_size;
        }

        class DeviceBuffer
        {
        public:
            explicit DeviceBuffer(std::size_t elements)
            {
                if (elements == 0)
                {
                    return;
                }

                const std::size_t bytes =
                    checked_product(elements, sizeof(float));

                check_cuda(
                    cudaMalloc(
                        reinterpret_cast<void**>(&data_),
                        bytes
                    ),
                    "cudaMalloc"
                );
            }

            ~DeviceBuffer()
            {
                if (data_ != nullptr)
                {
                    cudaFree(data_);
                }
            }

            DeviceBuffer(const DeviceBuffer&) = delete;

            DeviceBuffer& operator=(
                const DeviceBuffer&
            ) = delete;

            float* data() const noexcept
            {
                return data_;
            }

        private:
            float* data_ = nullptr;
        };

        __global__ void matrix_multiply_kernel(
            const float* a,
            const float* b,
            float* output,
            std::size_t rows,
            std::size_t inner,
            std::size_t cols,
            std::size_t column_tiles,
            std::size_t total_tiles
        )
        {
            __shared__ float tile_a[tile_size][tile_size];
            __shared__ float tile_b[tile_size][tile_size];

            const unsigned int tx = threadIdx.x;
            const unsigned int ty = threadIdx.y;

            for (
                std::size_t tile = blockIdx.x;
                tile < total_tiles;
                tile += gridDim.x
            )
            {
                const std::size_t row =
                    (tile / column_tiles) * tile_size + ty;

                const std::size_t col =
                    (tile % column_tiles) * tile_size + tx;

                float sum = 0.0f;

                const std::size_t inner_tiles =
                    1 + (inner - 1) / tile_size;

                for (
                    std::size_t k_tile = 0;
                    k_tile < inner_tiles;
                    ++k_tile
                )
                {
                    const std::size_t a_col =
                        k_tile * tile_size + tx;

                    const std::size_t b_row =
                        k_tile * tile_size + ty;

                    tile_a[ty][tx] =
                        row < rows && a_col < inner
                            ? a[row * inner + a_col]
                            : 0.0f;

                    tile_b[ty][tx] =
                        b_row < inner && col < cols
                            ? b[b_row * cols + col]
                            : 0.0f;

                    __syncthreads();

                    for (
                        unsigned int k = 0;
                        k < tile_size;
                        ++k
                    )
                    {
                        sum +=
                            tile_a[ty][k] *
                            tile_b[k][tx];
                    }

                    __syncthreads();
                }

                if (row < rows && col < cols)
                {
                    output[row * cols + col] = sum;
                }
            }
        }
    }

    std::vector<float> matrix_multiply(
        const std::vector<float>& a,
        const std::vector<float>& b,
        std::size_t rows,
        std::size_t inner,
        std::size_t cols
    )
    {
        const std::size_t a_count =
            checked_product(rows, inner);

        const std::size_t b_count =
            checked_product(inner, cols);

        const std::size_t output_count =
            checked_product(rows, cols);

        if (a.size() != a_count || b.size() != b_count)
        {
            throw std::invalid_argument(
                "Matrix dimensions do not match input sizes"
            );
        }

        std::vector<float> output(output_count, 0.0f);

        if (output_count == 0 || inner == 0)
        {
            return output;
        }

        const std::size_t a_bytes =
            checked_product(a_count, sizeof(float));

        const std::size_t b_bytes =
            checked_product(b_count, sizeof(float));

        const std::size_t output_bytes =
            checked_product(output_count, sizeof(float));

        const std::size_t column_tiles = tile_count(cols);

        const std::size_t total_tiles =
            checked_product(tile_count(rows), column_tiles);

        DeviceBuffer device_a(a_count);
        DeviceBuffer device_b(b_count);
        DeviceBuffer device_output(output_count);

        check_cuda(
            cudaMemcpy(
                device_a.data(),
                a.data(),
                a_bytes,
                cudaMemcpyHostToDevice
            ),
            "Copy matrix A"
        );

        check_cuda(
            cudaMemcpy(
                device_b.data(),
                b.data(),
                b_bytes,
                cudaMemcpyHostToDevice
            ),
            "Copy matrix B"
        );

        const dim3 threads(tile_size, tile_size);

        const unsigned int blocks =
            static_cast<unsigned int>(
                std::min<std::size_t>(total_tiles, 65535)
            );

        matrix_multiply_kernel<<<blocks, threads>>>(
            device_a.data(),
            device_b.data(),
            device_output.data(),
            rows,
            inner,
            cols,
            column_tiles,
            total_tiles
        );

        check_cuda(
            cudaGetLastError(),
            "Launch matrix_multiply_kernel"
        );

        // The blocking copy also waits for the kernel.
        check_cuda(
            cudaMemcpy(
                output.data(),
                device_output.data(),
                output_bytes,
                cudaMemcpyDeviceToHost
            ),
            "Copy matrix result"
        );

        return output;
    }
}