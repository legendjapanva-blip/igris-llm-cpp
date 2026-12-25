#include "engine/cuda/cuda_attention.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <cfloat>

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

        std::size_t checked_product(
            std::size_t a,
            std::size_t b
        )
        {
            if (b != 0 &&
                a > std::numeric_limits<std::size_t>::max() / b)
            {
                throw std::length_error(
                    "Attention buffer size overflow"
                );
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
                    throw std::logic_error(
                        "Attention tensor has no CUDA device"
                    );
                }

                check_cuda(
                    cudaGetDevice(&previous_),
                    "Get current CUDA device"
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

        class DeviceBuffer
        {
        public:
            explicit DeviceBuffer(std::size_t count)
            {
                if (count == 0)
                {
                    return;
                }

                const std::size_t bytes =
                    checked_product(count, sizeof(float));

                check_cuda(
                    cudaMalloc(
                        reinterpret_cast<void**>(&data_),
                        bytes
                    ),
                    "Allocate attention buffer"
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
            DeviceBuffer& operator=(const DeviceBuffer&) = delete;

            float* data() const noexcept
            {
                return data_;
            }

        private:
            float* data_ = nullptr;
        };

        struct Dimensions
        {
            std::size_t tokens;
            std::size_t width;
            std::size_t heads;
            std::size_t head_width;
            std::size_t score_count;
            float scale;
        };

        Dimensions validate_inputs(
            const DeviceTensor& query,
            const DeviceTensor& key,
            const DeviceTensor& value,
            std::size_t heads
        )
        {
            if (query.device_index() < 0 ||
                query.device_index() != key.device_index() ||
                query.device_index() != value.device_index())
            {
                throw std::invalid_argument(
                    "Q, K and V must share a valid CUDA device"
                );
            }

            if (query.rows() != key.rows() ||
                query.rows() != value.rows() ||
                query.cols() != key.cols() ||
                query.cols() != value.cols())
            {
                throw std::invalid_argument(
                    "Q, K and V shapes must match"
                );
            }

            if (heads == 0 ||
                query.cols() == 0 ||
                query.cols() % heads != 0)
            {
                throw std::invalid_argument(
                    "Attention width must be divisible by heads"
                );
            }

            const std::size_t tokens = query.rows();
            const std::size_t width = query.cols();
            const std::size_t head_width = width / heads;

            const std::size_t score_count =
                checked_product(
                    checked_product(tokens, heads),
                    tokens
                );

            const float scale =
                1.0f / std::sqrt(
                    static_cast<float>(head_width)
                );

            return Dimensions{
                tokens,
                width,
                heads,
                head_width,
                score_count,
                scale
            };
        }

        void validate_gradient(
            const DeviceTensor& query,
            const DeviceTensor& gradient
        )
        {
            if (query.device_index() != gradient.device_index() ||
                query.rows() != gradient.rows() ||
                query.cols() != gradient.cols())
            {
                throw std::invalid_argument(
                    "Attention output gradient shape or device mismatch"
                );
            }
        }

        __global__ void score_kernel(
            const float* query,
            const float* key,
            float* scores,
            std::size_t tokens,
            std::size_t heads,
            std::size_t head_width,
            std::size_t score_count,
            float scale
        )
        {
            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t index = start;
                index < score_count;
                index += stride
            )
            {
                const std::size_t key_position =
                    index % tokens;

                const std::size_t head =
                    (index / tokens) % heads;

                const std::size_t query_position =
                    index / (tokens * heads);

                if (key_position > query_position)
                {
                    scores[index] = -FLT_MAX;
                    continue;
                }

                const std::size_t query_base =
                    query_position * heads * head_width +
                    head * head_width;

                const std::size_t key_base =
                    key_position * heads * head_width +
                    head * head_width;

                float dot = 0.0f;

                for (
                    std::size_t d = 0;
                    d < head_width;
                    ++d
                )
                {
                    dot +=
                        query[query_base + d] *
                        key[key_base + d];
                }

                scores[index] = dot * scale;
            }
        }

        __global__ void softmax_rows_kernel(
            const float* scores,
            float* probabilities,
            std::size_t tokens,
            std::size_t heads
        )
        {
            const std::size_t row_count =
                tokens * heads;

            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t row = start;
                row < row_count;
                row += stride
            )
            {
                const std::size_t query_position =
                    row / heads;

                const std::size_t score_base =
                    row * tokens;

                float maximum = -FLT_MAX;

                for (
                    std::size_t j = 0;
                    j <= query_position;
                    ++j
                )
                {
                    maximum = fmaxf(
                        maximum,
                        scores[score_base + j]
                    );
                }

                float denominator = 0.0f;

                for (
                    std::size_t j = 0;
                    j <= query_position;
                    ++j
                )
                {
                    denominator += expf(
                        scores[score_base + j] - maximum
                    );
                }

                for (std::size_t j = 0; j < tokens; ++j)
                {
                    if (j > query_position)
                    {
                        probabilities[score_base + j] = 0.0f;
                    }
                    else
                    {
                        probabilities[score_base + j] =
                            expf(
                                scores[score_base + j] -
                                maximum
                            ) / denominator;
                    }
                }
            }
        }

        __global__ void attention_output_kernel(
            const float* probabilities,
            const float* value,
            float* output,
            std::size_t tokens,
            std::size_t heads,
            std::size_t head_width,
            std::size_t width
        )
        {
            const std::size_t count = tokens * width;

            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t index = start;
                index < count;
                index += stride
            )
            {
                const std::size_t query_position =
                    index / width;

                const std::size_t feature =
                    index % width;

                const std::size_t head =
                    feature / head_width;

                const std::size_t d =
                    feature % head_width;

                const std::size_t probability_base =
                    (query_position * heads + head) *
                    tokens;

                float sum = 0.0f;

                for (
                    std::size_t j = 0;
                    j <= query_position;
                    ++j
                )
                {
                    const std::size_t value_index =
                        j * width +
                        head * head_width +
                        d;

                    sum +=
                        probabilities[probability_base + j] *
                        value[value_index];
                }

                output[index] = sum;
            }
        }

        __global__ void probability_gradient_kernel(
            const float* output_gradient,
            const float* value,
            float* probability_gradient,
            std::size_t tokens,
            std::size_t heads,
            std::size_t head_width,
            std::size_t width,
            std::size_t score_count
        )
        {
            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t index = start;
                index < score_count;
                index += stride
            )
            {
                const std::size_t key_position =
                    index % tokens;

                const std::size_t head =
                    (index / tokens) % heads;

                const std::size_t query_position =
                    index / (tokens * heads);

                if (key_position > query_position)
                {
                    probability_gradient[index] = 0.0f;
                    continue;
                }

                float sum = 0.0f;

                for (
                    std::size_t d = 0;
                    d < head_width;
                    ++d
                )
                {
                    const std::size_t output_index =
                        query_position * width +
                        head * head_width +
                        d;

                    const std::size_t value_index =
                        key_position * width +
                        head * head_width +
                        d;

                    sum +=
                        output_gradient[output_index] *
                        value[value_index];
                }

                probability_gradient[index] = sum;
            }
        }

        __device__ float block_sum(
            float value,
            float* shared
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

            const float result = shared[0];
            __syncthreads();

            return result;
        }

        __global__ void score_gradient_kernel(
            const float* probabilities,
            const float* probability_gradient,
            float* score_gradient,
            std::size_t tokens,
            std::size_t heads
        )
        {
            __shared__ float shared[threads];

            const std::size_t row_count =
                tokens * heads;

            for (
                std::size_t row = blockIdx.x;
                row < row_count;
                row += gridDim.x
            )
            {
                const std::size_t query_position =
                    row / heads;

                const std::size_t base = row * tokens;

                float local_sum = 0.0f;

                for (
                    std::size_t j = threadIdx.x;
                    j <= query_position;
                    j += blockDim.x
                )
                {
                    local_sum +=
                        probabilities[base + j] *
                        probability_gradient[base + j];
                }

                const float weighted_mean =
                    block_sum(local_sum, shared);

                for (
                    std::size_t j = threadIdx.x;
                    j < tokens;
                    j += blockDim.x
                )
                {
                    if (j > query_position)
                    {
                        score_gradient[base + j] = 0.0f;
                    }
                    else
                    {
                        score_gradient[base + j] =
                            probabilities[base + j] *
                            (
                                probability_gradient[base + j] -
                                weighted_mean
                            );
                    }
                }

                __syncthreads();
            }
        }

        __global__ void query_gradient_kernel(
            const float* score_gradient,
            const float* key,
            float* query_gradient,
            std::size_t tokens,
            std::size_t heads,
            std::size_t head_width,
            std::size_t width,
            float scale
        )
        {
            const std::size_t count = tokens * width;

            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t index = start;
                index < count;
                index += stride
            )
            {
                const std::size_t query_position =
                    index / width;

                const std::size_t feature =
                    index % width;

                const std::size_t head =
                    feature / head_width;

                const std::size_t d =
                    feature % head_width;

                const std::size_t score_base =
                    (query_position * heads + head) *
                    tokens;

                float sum = 0.0f;

                for (
                    std::size_t j = 0;
                    j <= query_position;
                    ++j
                )
                {
                    const std::size_t key_index =
                        j * width +
                        head * head_width +
                        d;

                    sum +=
                        score_gradient[score_base + j] *
                        key[key_index];
                }

                query_gradient[index] = sum * scale;
            }
        }

        __global__ void key_value_gradient_kernel(
            const float* probabilities,
            const float* score_gradient,
            const float* query,
            const float* output_gradient,
            float* key_gradient,
            float* value_gradient,
            std::size_t tokens,
            std::size_t heads,
            std::size_t head_width,
            std::size_t width,
            float scale
        )
        {
            const std::size_t count = tokens * width;

            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(gridDim.x) *
                blockDim.x;

            for (
                std::size_t index = start;
                index < count;
                index += stride
            )
            {
                const std::size_t key_position =
                    index / width;

                const std::size_t feature =
                    index % width;

                const std::size_t head =
                    feature / head_width;

                const std::size_t d =
                    feature % head_width;

                float dk = 0.0f;
                float dv = 0.0f;

                for (
                    std::size_t query_position = key_position;
                    query_position < tokens;
                    ++query_position
                )
                {
                    const std::size_t row =
                        (query_position * heads + head) *
                        tokens;

                    const std::size_t query_index =
                        query_position * width + feature;

                    const std::size_t output_index =
                        query_position * width + feature;

                    const float probability =
                        probabilities[row + key_position];

                    dv +=
                        probability *
                        output_gradient[output_index];

                    dk +=
                        score_gradient[row + key_position] *
                        query[query_index] *
                        scale;
                }

                key_gradient[index] = dk;
                value_gradient[index] = dv;
            }
        }

        unsigned int block_count(std::size_t count)
        {
            return static_cast<unsigned int>(
                std::min<std::size_t>(
                    1 + (count - 1) / threads,
                    65535
                )
            );
        }
    }

    DeviceTensor causal_attention_forward(
        const DeviceTensor& query,
        const DeviceTensor& key,
        const DeviceTensor& value,
        std::size_t heads
    )
    {
        const Dimensions dims =
            validate_inputs(query, key, value, heads);

        DeviceGuard guard(query.device_index());

        DeviceTensor output(dims.tokens, dims.width);

        if (dims.tokens == 0)
        {
            return output;
        }

        DeviceBuffer scores(dims.score_count);
        DeviceBuffer probabilities(dims.score_count);

        score_kernel<<<
            block_count(dims.score_count),
            threads
        >>>(
            query.data_,
            key.data_,
            scores.data(),
            dims.tokens,
            dims.heads,
            dims.head_width,
            dims.score_count,
            dims.scale
        );

        check_cuda(
            cudaGetLastError(),
            "Launch attention score kernel"
        );

        softmax_rows_kernel<<<
            block_count(dims.tokens * dims.heads),
            threads
        >>>(
            scores.data(),
            probabilities.data(),
            dims.tokens,
            dims.heads
        );

        check_cuda(
            cudaGetLastError(),
            "Launch causal softmax kernel"
        );

        attention_output_kernel<<<
            block_count(query.size()),
            threads
        >>>(
            probabilities.data(),
            value.data_,
            output.data_,
            dims.tokens,
            dims.heads,
            dims.head_width,
            dims.width
        );

        check_cuda(
            cudaGetLastError(),
            "Launch attention output kernel"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "Synchronize attention forward"
        );

        return output;
    }

    CausalAttentionGradients causal_attention_backward(
        const DeviceTensor& query,
        const DeviceTensor& key,
        const DeviceTensor& value,
        const DeviceTensor& output_gradient,
        std::size_t heads
    )
    {
        const Dimensions dims =
            validate_inputs(query, key, value, heads);

        validate_gradient(query, output_gradient);

        DeviceGuard guard(query.device_index());

        DeviceTensor query_gradient(
            dims.tokens,
            dims.width
        );

        DeviceTensor key_gradient(
            dims.tokens,
            dims.width
        );

        DeviceTensor value_gradient(
            dims.tokens,
            dims.width
        );

        if (dims.tokens == 0)
        {
            return {
                std::move(query_gradient),
                std::move(key_gradient),
                std::move(value_gradient)
            };
        }

        DeviceBuffer scores(dims.score_count);
        DeviceBuffer probabilities(dims.score_count);
        DeviceBuffer probability_gradient(dims.score_count);
        DeviceBuffer score_gradient(dims.score_count);

        score_kernel<<<
            block_count(dims.score_count),
            threads
        >>>(
            query.data_,
            key.data_,
            scores.data(),
            dims.tokens,
            dims.heads,
            dims.head_width,
            dims.score_count,
            dims.scale
        );

        check_cuda(
            cudaGetLastError(),
            "Launch backward attention scores"
        );

        softmax_rows_kernel<<<
            block_count(dims.tokens * dims.heads),
            threads
        >>>(
            scores.data(),
            probabilities.data(),
            dims.tokens,
            dims.heads
        );

        check_cuda(
            cudaGetLastError(),
            "Launch backward attention softmax"
        );

        probability_gradient_kernel<<<
            block_count(dims.score_count),
            threads
        >>>(
            output_gradient.data_,
            value.data_,
            probability_gradient.data(),
            dims.tokens,
            dims.heads,
            dims.head_width,
            dims.width,
            dims.score_count
        );

        check_cuda(
            cudaGetLastError(),
            "Launch probability gradient"
        );

        score_gradient_kernel<<<
            block_count(dims.tokens * dims.heads),
            threads
        >>>(
            probabilities.data(),
            probability_gradient.data(),
            score_gradient.data(),
            dims.tokens,
            dims.heads
        );

        check_cuda(
            cudaGetLastError(),
            "Launch softmax gradient"
        );

        query_gradient_kernel<<<
            block_count(query.size()),
            threads
        >>>(
            score_gradient.data(),
            key.data_,
            query_gradient.data_,
            dims.tokens,
            dims.heads,
            dims.head_width,
            dims.width,
            dims.scale
        );

        check_cuda(
            cudaGetLastError(),
            "Launch query gradient"
        );

        key_value_gradient_kernel<<<
            block_count(query.size()),
            threads
        >>>(
            probabilities.data(),
            score_gradient.data(),
            query.data_,
            output_gradient.data_,
            key_gradient.data_,
            value_gradient.data_,
            dims.tokens,
            dims.heads,
            dims.head_width,
            dims.width,
            dims.scale
        );

        check_cuda(
            cudaGetLastError(),
            "Launch key/value gradients"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "Synchronize attention backward"
        );

        return {
            std::move(query_gradient),
            std::move(key_gradient),
            std::move(value_gradient)
        };
    }
}