#pragma once

#include "engine/cuda/device_tensor.hpp"

#include <cstddef>
#include <memory>

namespace igris::cuda_backend
{
    class CudaVariable
    {
    public:
        explicit CudaVariable(
            DeviceTensor value,
            bool requires_grad = true
        );

        const DeviceTensor& value() const noexcept;
        const DeviceTensor* grad() const noexcept;
        bool requires_grad() const noexcept;

        CudaVariable relu() const;

        CudaVariable layer_norm(
            float epsilon = 0.00001f
        ) const;

        void backward();
        void backward(DeviceTensor seed);

        void sgd_step(float learning_rate);

        friend CudaVariable add(
            const CudaVariable& a,
            const CudaVariable& b
        );

        friend CudaVariable matmul(
            const CudaVariable& a,
            const CudaVariable& b
        );

        friend CudaVariable causal_attention(
            const CudaVariable& query,
            const CudaVariable& key,
            const CudaVariable& value,
            std::size_t heads
        );

    private:
        struct Node;

        std::shared_ptr<Node> node_;

        explicit CudaVariable(std::shared_ptr<Node> node);
    };

    CudaVariable add(
        const CudaVariable& a,
        const CudaVariable& b
    );

    CudaVariable matmul(
        const CudaVariable& a,
        const CudaVariable& b
    );

    CudaVariable causal_attention(
        const CudaVariable& query,
        const CudaVariable& key,
        const CudaVariable& value,
        std::size_t heads
    );
}