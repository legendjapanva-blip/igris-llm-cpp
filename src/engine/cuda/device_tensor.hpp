#pragma once

#include <cstddef>
#include <vector>

namespace igris::cuda_backend
{
    struct CausalAttentionGradients;

    class DeviceTensor
    {
    public:
        DeviceTensor(std::size_t rows, std::size_t cols);

        ~DeviceTensor();

        DeviceTensor(const DeviceTensor&) = delete;
        DeviceTensor& operator=(const DeviceTensor&) = delete;

        DeviceTensor(DeviceTensor&& other) noexcept;
        DeviceTensor& operator=(DeviceTensor&& other) noexcept;

        static DeviceTensor from_host(
            const std::vector<float>& values,
            std::size_t rows,
            std::size_t cols
        );

        std::vector<float> to_host() const;

        DeviceTensor clone() const;
        DeviceTensor scaled(float factor) const;

        std::size_t rows() const noexcept;
        std::size_t cols() const noexcept;
        std::size_t size() const noexcept;
        int device_index() const noexcept;

        friend DeviceTensor add(
            const DeviceTensor& a,
            const DeviceTensor& b
        );

        friend DeviceTensor matmul(
            const DeviceTensor& a,
            const DeviceTensor& b
        );

        friend DeviceTensor transpose(
            const DeviceTensor& input
        );

        friend DeviceTensor relu(
            const DeviceTensor& input
        );

        friend DeviceTensor relu_backward(
            const DeviceTensor& input,
            const DeviceTensor& gradient
        );

        friend DeviceTensor layer_norm(
            const DeviceTensor& input,
            float epsilon
        );

        friend DeviceTensor layer_norm_backward(
            const DeviceTensor& input,
            const DeviceTensor& gradient,
            float epsilon
        );

        friend DeviceTensor causal_attention_forward(
            const DeviceTensor& query,
            const DeviceTensor& key,
            const DeviceTensor& value,
            std::size_t heads
        );

        friend CausalAttentionGradients causal_attention_backward(
            const DeviceTensor& query,
            const DeviceTensor& key,
            const DeviceTensor& value,
            const DeviceTensor& output_gradient,
            std::size_t heads
        );

    private:
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        std::size_t size_ = 0;

        int device_ = -1;
        float* data_ = nullptr;

        void release() noexcept;
    };

    DeviceTensor add(
        const DeviceTensor& a,
        const DeviceTensor& b
    );

    DeviceTensor matmul(
        const DeviceTensor& a,
        const DeviceTensor& b
    );

    DeviceTensor transpose(
        const DeviceTensor& input
    );

    DeviceTensor relu(
        const DeviceTensor& input
    );

    DeviceTensor relu_backward(
        const DeviceTensor& input,
        const DeviceTensor& gradient
    );

    DeviceTensor layer_norm(
        const DeviceTensor& input,
        float epsilon = 0.00001f
    );

    DeviceTensor layer_norm_backward(
        const DeviceTensor& input,
        const DeviceTensor& gradient,
        float epsilon
    );
}