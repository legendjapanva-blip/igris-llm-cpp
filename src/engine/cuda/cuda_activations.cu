#include "engine/cuda/device_tensor.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace igris::cuda_backend
{
    namespace
    {
        constexpr unsigned int threads = 256;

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
                    "Get current device"
                );

                if (previous_ != device)
                {
                    check_cuda(
                        cudaSetDevice(device),
                        "Select CUDA device"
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

        void validate_gradient(
            const DeviceTensor& input,
            const DeviceTensor& gradient
        )
        {
            if (input.device_index() < 0 ||
                input.device_index() != gradient.device_index())
            {
                throw std::invalid_argument(
                    "Input and gradient must share a CUDA device"
                );
            }

            if (input.rows() != gradient.rows() ||
                input.cols() != gradient.cols())
            {
                throw std::invalid_argument(
                    "Gradient shape mismatch"
                );
            }
        }

        void validate_norm(
            const DeviceTensor& input,
            float epsilon
        )
        {
            if (input.cols() == 0)
            {
                throw std::invalid_argument(
                    "Layer normalization requires nonempty rows"
                );
            }

            if (!std::isfinite(epsilon) || epsilon <= 0.0f)
            {
                throw std::invalid_argument(
                    "Epsilon must be finite and positive"
                );
            }
        }

        unsigned int element_blocks(std::size_t count)
        {
            return static_cast<unsigned int>(
                std::min<std::size_t>(
                    1 + (count - 1) / threads,
                    65535
                )
            );
        }

        __global__ void relu_kernel(
            const float* input,
            float* output,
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
                output[i] =
                    input[i] > 0.0f ? input[i] : 0.0f;
            }
        }

        __global__ void relu_backward_kernel(
            const float* input,
            const float* gradient,
            float* output,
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
                output[i] =
                    input[i] > 0.0f ? gradient[i] : 0.0f;
            }
        }

        // Every thread in the block must call this function.
        __device__ double block_sum(
            double value,
            double* shared
        )
        {
            const unsigned int tid = threadIdx.x;

            shared[tid] = value;

            __syncthreads();

            for (
                unsigned int offset = blockDim.x / 2;
                offset > 0;
                offset /= 2
            )
            {
                if (tid < offset)
                {
                    shared[tid] += shared[tid + offset];
                }

                __syncthreads();
            }

            const double result = shared[0];

            __syncthreads();

            return result;
        }

        __device__ void row_statistics(
            const float* input,
            std::size_t base,
            std::size_t cols,
            double epsilon,
            double* shared,
            double& mean,
            double& inverse_std
        )
        {
            double local_sum = 0.0;

            for (
                std::size_t col = threadIdx.x;
                col < cols;
                col += blockDim.x
            )
            {
                local_sum += input[base + col];
            }

            mean =
                block_sum(local_sum, shared) /
                static_cast<double>(cols);

            double local_variance = 0.0;

            for (
                std::size_t col = threadIdx.x;
                col < cols;
                col += blockDim.x
            )
            {
                const double difference =
                    static_cast<double>(
                        input[base + col]
                    ) - mean;

                local_variance +=
                    difference * difference;
            }

            const double variance =
                block_sum(local_variance, shared) /
                static_cast<double>(cols);

            inverse_std =
                1.0 / sqrt(variance + epsilon);
        }

        __global__ void layer_norm_kernel(
            const float* input,
            float* output,
            std::size_t rows,
            std::size_t cols,
            float epsilon
        )
        {
            __shared__ double shared[threads];

            for (
                std::size_t row = blockIdx.x;
                row < rows;
                row += gridDim.x
            )
            {
                const std::size_t base = row * cols;

                double mean = 0.0;
                double inverse_std = 0.0;

                row_statistics(
                    input,
                    base,
                    cols,
                    static_cast<double>(epsilon),
                    shared,
                    mean,
                    inverse_std
                );

                for (
                    std::size_t col = threadIdx.x;
                    col < cols;
                    col += blockDim.x
                )
                {
                    output[base + col] =
                        static_cast<float>(
                            (input[base + col] - mean) *
                            inverse_std
                        );
                }
            }
        }

        __global__ void layer_norm_backward_kernel(
            const float* input,
            const float* gradient,
            float* output,
            std::size_t rows,
            std::size_t cols,
            float epsilon
        )
        {
            __shared__ double shared[threads];

            for (
                std::size_t row = blockIdx.x;
                row < rows;
                row += gridDim.x
            )
            {
                const std::size_t base = row * cols;

                double mean = 0.0;
                double inverse_std = 0.0;

                row_statistics(
                    input,
                    base,
                    cols,
                    static_cast<double>(epsilon),
                    shared,
                    mean,
                    inverse_std
                );

                double gradient_sum = 0.0;
                double gradient_normalized_sum = 0.0;

                for (
                    std::size_t col = threadIdx.x;
                    col < cols;
                    col += blockDim.x
                )
                {
                    const double normalized =
                        (input[base + col] - mean) *
                        inverse_std;

                    const double g = gradient[base + col];

                    gradient_sum += g;

                    gradient_normalized_sum +=
                        g * normalized;
                }

                const double mean_gradient =
                    block_sum(gradient_sum, shared) /
                    static_cast<double>(cols);

                const double mean_gradient_normalized =
                    block_sum(
                        gradient_normalized_sum,
                        shared
                    ) / static_cast<double>(cols);

                for (
                    std::size_t col = threadIdx.x;
                    col < cols;
                    col += blockDim.x
                )
                {
                    const double normalized =
                        (input[base + col] - mean) *
                        inverse_std;

                    const double g = gradient[base + col];

                    output[base + col] =
                        static_cast<float>(
                            inverse_std *
                            (
                                g -
                                mean_gradient -
                                normalized *
                                mean_gradient_normalized
                            )
                        );
                }
            }
        }

        unsigned int row_blocks(std::size_t rows)
        {
            return static_cast<unsigned int>(
                std::min<std::size_t>(rows, 65535)
            );
        }
    }

    DeviceTensor relu(const DeviceTensor& input)
    {
        DeviceGuard guard(input.device_);

        DeviceTensor output(input.rows_, input.cols_);

        if (input.size_ == 0)
        {
            return output;
        }

        relu_kernel<<<element_blocks(input.size_), threads>>>(
            input.data_,
            output.data_,
            input.size_
        );

        check_cuda(
            cudaGetLastError(),
            "Launch ReLU"
        );

        return output;
    }

    DeviceTensor relu_backward(
        const DeviceTensor& input,
        const DeviceTensor& gradient
    )
    {
        validate_gradient(input, gradient);

        DeviceGuard guard(input.device_);

        DeviceTensor output(input.rows_, input.cols_);

        if (input.size_ == 0)
        {
            return output;
        }

        relu_backward_kernel<<<
            element_blocks(input.size_), threads
        >>>(
            input.data_,
            gradient.data_,
            output.data_,
            input.size_
        );

        check_cuda(
            cudaGetLastError(),
            "Launch ReLU backward"
        );

        return output;
    }

    DeviceTensor layer_norm(
        const DeviceTensor& input,
        float epsilon
    )
    {
        validate_norm(input, epsilon);

        DeviceGuard guard(input.device_);

        DeviceTensor output(input.rows_, input.cols_);

        if (input.rows_ == 0)
        {
            return output;
        }

        layer_norm_kernel<<<
            row_blocks(input.rows_), threads
        >>>(
            input.data_,
            output.data_,
            input.rows_,
            input.cols_,
            epsilon
        );

        check_cuda(
            cudaGetLastError(),
            "Launch layer normalization"
        );

        return output;
    }

    DeviceTensor layer_norm_backward(
        const DeviceTensor& input,
        const DeviceTensor& gradient,
        float epsilon
    )
    {
        validate_norm(input, epsilon);
        validate_gradient(input, gradient);

        DeviceGuard guard(input.device_);

        DeviceTensor output(input.rows_, input.cols_);

        if (input.rows_ == 0)
        {
            return output;
        }

        layer_norm_backward_kernel<<<
            row_blocks(input.rows_), threads
        >>>(
            input.data_,
            gradient.data_,
            output.data_,
            input.rows_,
            input.cols_,
            epsilon
        );

        check_cuda(
            cudaGetLastError(),
            "Launch layer normalization backward"
        );

        return output;
    }
}