#include "engine/cuda/device_tensor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace igris::cuda_backend
{
    namespace
    {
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

        class DeviceGuard
        {
        public:
            explicit DeviceGuard(int device)
            {
                if (device < 0)
                {
                    throw std::logic_error(
                        "Tensor has no CUDA device"
                    );
                }

                check_cuda(
                    cudaGetDevice(&previous_),
                    "cudaGetDevice"
                );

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

        __global__ void transpose_kernel(
            const float* input,
            float* output,
            std::size_t rows,
            std::size_t cols,
            std::size_t count
        )
        {
            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t i = start;
                i < count;
                i += stride
            )
            {
                const std::size_t row = i / cols;
                const std::size_t col = i % cols;

                output[col * rows + row] = input[i];
            }
        }
    }

    DeviceTensor DeviceTensor::clone() const
    {
        DeviceGuard guard(device_);

        DeviceTensor output(rows_, cols_);

        if (size_ != 0)
        {
            check_cuda(
                cudaMemcpy(
                    output.data_,
                    data_,
                    size_ * sizeof(float),
                    cudaMemcpyDeviceToDevice
                ),
                "Clone device tensor"
            );
        }

        return output;
    }

    DeviceTensor transpose(
        const DeviceTensor& input
    )
    {
        DeviceGuard guard(input.device_);

        DeviceTensor output(
            input.cols_,
            input.rows_
        );

        if (input.size_ == 0)
        {
            return output;
        }

        constexpr unsigned int threads = 256;

        const std::size_t required_blocks =
            1 + (input.size_ - 1) / threads;

        const unsigned int blocks =
            static_cast<unsigned int>(
                std::min<std::size_t>(
                    required_blocks,
                    65535
                )
            );

        transpose_kernel<<<blocks, threads>>>(
            input.data_,
            output.data_,
            input.rows_,
            input.cols_,
            input.size_
        );

        check_cuda(
            cudaGetLastError(),
            "Launch transpose kernel"
        );

        return output;
    }
}
#include <cmath>

namespace igris::cuda_backend
{
    namespace
    {
        __global__ void scale_tensor_kernel(
            const float* input,
            float* output,
            std::size_t count,
            float factor
        )
        {
            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t i = start;
                i < count;
                i += stride
            )
            {
                output[i] = input[i] * factor;
            }
        }
    }

    DeviceTensor DeviceTensor::scaled(float factor) const
    {
        if (!std::isfinite(factor))
        {
            throw std::invalid_argument(
                "Scale factor must be finite"
            );
        }

        DeviceGuard guard(device_);

        DeviceTensor output(rows_, cols_);

        if (size_ == 0)
        {
            return output;
        }

        constexpr unsigned int threads = 256;

        const std::size_t required_blocks =
            1 + (size_ - 1) / threads;

        const unsigned int blocks =
            static_cast<unsigned int>(
                std::min<std::size_t>(
                    required_blocks,
                    65535
                )
            );

        scale_tensor_kernel<<<blocks, threads>>>(
            data_,
            output.data_,
            size_,
            factor
        );

        check_cuda(
            cudaGetLastError(),
            "Launch scale tensor kernel"
        );

        return output;
    }
}