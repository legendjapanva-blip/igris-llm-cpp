#include "engine/cuda/device_tensor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace igris::cuda_backend
{
    namespace
    {
        constexpr unsigned int threads_per_block = 256;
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
                throw std::length_error("Tensor size overflow");
            }

            return a * b;
        }

        class DeviceGuard
        {
        public:
            explicit DeviceGuard(int device)
            {
                if (device < 0)
                {
                    throw std::logic_error("Tensor has no device");
                }

                check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");

                if (previous_ != device)
                {
                    check_cuda(
                        cudaSetDevice(device),
                        "cudaSetDevice"
                    );

                    changed_ = true;
                }
            }

            ~DeviceGuard()
            {
                if (changed_)
                {
                    cudaSetDevice(previous_);
                }
            }

            DeviceGuard(const DeviceGuard&) = delete;
            DeviceGuard& operator=(const DeviceGuard&) = delete;

        private:
            int previous_ = -1;
            bool changed_ = false;
        };

        __global__ void add_kernel(
            const float* a,
            const float* b,
            float* output,
            std::size_t count
        )
        {
            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) * blockDim.x;

            for (std::size_t i = start; i < count; i += stride)
            {
                output[i] = a[i] + b[i];
            }
        }

        __global__ void matmul_kernel(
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

            const std::size_t inner_tiles =
                1 + (inner - 1) / tile_size;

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
                        sum += tile_a[ty][k] * tile_b[k][tx];
                    }

                    __syncthreads();
                }

                if (row < rows && col < cols)
                {
                    output[row * cols + col] = sum;
                }
            }
        }

        void validate_devices(int a, int b)
        {
            if (a < 0 || b < 0)
            {
                throw std::logic_error(
                    "Operation on moved-from tensor"
                );
            }

            if (a != b)
            {
                throw std::invalid_argument(
                    "Tensors must be on the same CUDA device"
                );
            }
        }
    }

    DeviceTensor::DeviceTensor(
        std::size_t rows,
        std::size_t cols
    )
        : rows_(rows),
          cols_(cols),
          size_(checked_product(rows, cols))
    {
        const std::size_t bytes =
            checked_product(size_, sizeof(float));

        check_cuda(cudaGetDevice(&device_), "cudaGetDevice");

        if (bytes == 0)
        {
            return;
        }

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&data_),
                bytes
            ),
            "Allocate device tensor"
        );

        const cudaError_t result = cudaMemset(data_, 0, bytes);

        if (result != cudaSuccess)
        {
            cudaFree(data_);
            data_ = nullptr;

            check_cuda(result, "Initialize device tensor");
        }
    }

    DeviceTensor::~DeviceTensor()
    {
        release();
    }

    void DeviceTensor::release() noexcept
    {
        if (data_ != nullptr)
        {
            int previous = -1;
            const bool have_previous =
                cudaGetDevice(&previous) == cudaSuccess;

            if (!have_previous || previous != device_)
            {
                cudaSetDevice(device_);
            }

            cudaFree(data_);

            if (have_previous && previous != device_)
            {
                cudaSetDevice(previous);
            }
        }

        data_ = nullptr;
        rows_ = 0;
        cols_ = 0;
        size_ = 0;
        device_ = -1;
    }

    DeviceTensor::DeviceTensor(DeviceTensor&& other) noexcept
        : rows_(std::exchange(other.rows_, 0)),
          cols_(std::exchange(other.cols_, 0)),
          size_(std::exchange(other.size_, 0)),
          device_(std::exchange(other.device_, -1)),
          data_(std::exchange(other.data_, nullptr))
    {
    }

    DeviceTensor& DeviceTensor::operator=(
        DeviceTensor&& other
    ) noexcept
    {
        if (this != &other)
        {
            release();

            rows_ = std::exchange(other.rows_, 0);
            cols_ = std::exchange(other.cols_, 0);
            size_ = std::exchange(other.size_, 0);
            device_ = std::exchange(other.device_, -1);
            data_ = std::exchange(other.data_, nullptr);
        }

        return *this;
    }

    DeviceTensor DeviceTensor::from_host(
        const std::vector<float>& values,
        std::size_t rows,
        std::size_t cols
    )
    {
        const std::size_t count = checked_product(rows, cols);

        if (values.size() != count)
        {
            throw std::invalid_argument(
                "Host values do not match tensor dimensions"
            );
        }

        DeviceTensor tensor(rows, cols);

        if (count != 0)
        {
            check_cuda(
                cudaMemcpy(
                    tensor.data_,
                    values.data(),
                    checked_product(count, sizeof(float)),
                    cudaMemcpyHostToDevice
                ),
                "Upload tensor"
            );
        }

        return tensor;
    }

    std::vector<float> DeviceTensor::to_host() const
    {
        DeviceGuard guard(device_);

        std::vector<float> values(size_);

        if (size_ != 0)
        {
            check_cuda(
                cudaMemcpy(
                    values.data(),
                    data_,
                    checked_product(size_, sizeof(float)),
                    cudaMemcpyDeviceToHost
                ),
                "Download tensor"
            );
        }

        return values;
    }

    std::size_t DeviceTensor::rows() const noexcept
    {
        return rows_;
    }

    std::size_t DeviceTensor::cols() const noexcept
    {
        return cols_;
    }

    std::size_t DeviceTensor::size() const noexcept
    {
        return size_;
    }

    int DeviceTensor::device_index() const noexcept
    {
        return device_;
    }

    DeviceTensor add(
        const DeviceTensor& a,
        const DeviceTensor& b
    )
    {
        validate_devices(a.device_, b.device_);

        if (a.rows_ != b.rows_ || a.cols_ != b.cols_)
        {
            throw std::invalid_argument(
                "Tensor shapes must match for addition"
            );
        }

        DeviceGuard guard(a.device_);

        DeviceTensor output(a.rows_, a.cols_);

        if (a.size_ == 0)
        {
            return output;
        }

        const std::size_t required_blocks =
            1 + (a.size_ - 1) / threads_per_block;

        const unsigned int blocks =
            static_cast<unsigned int>(
                std::min<std::size_t>(required_blocks, 65535)
            );

        add_kernel<<<blocks, threads_per_block>>>(
            a.data_,
            b.data_,
            output.data_,
            a.size_
        );

        check_cuda(cudaGetLastError(), "Launch tensor addition");

        return output;
    }

    DeviceTensor matmul(
        const DeviceTensor& a,
        const DeviceTensor& b
    )
    {
        validate_devices(a.device_, b.device_);

        if (a.cols_ != b.rows_)
        {
            throw std::invalid_argument(
                "Incompatible matrix dimensions"
            );
        }

        DeviceGuard guard(a.device_);

        DeviceTensor output(a.rows_, b.cols_);

        if (output.size_ == 0 || a.cols_ == 0)
        {
            return output;
        }

        const std::size_t row_tiles =
            1 + (a.rows_ - 1) / tile_size;

        const std::size_t column_tiles =
            1 + (b.cols_ - 1) / tile_size;

        const std::size_t total_tiles =
            checked_product(row_tiles, column_tiles);

        const unsigned int blocks =
            static_cast<unsigned int>(
                std::min<std::size_t>(total_tiles, 65535)
            );

        const dim3 threads(tile_size, tile_size);

        matmul_kernel<<<blocks, threads>>>(
            a.data_,
            b.data_,
            output.data_,
            a.rows_,
            a.cols_,
            b.cols_,
            column_tiles,
            total_tiles
        );

        check_cuda(cudaGetLastError(), "Launch tensor matmul");

        return output;
    }
}