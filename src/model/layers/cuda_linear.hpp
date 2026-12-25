#pragma once

#include "engine/cuda/cuda_autograd.hpp"

#include <cstddef>

namespace igris::cuda_backend
{
    class CudaLinear
    {
    public:
        CudaLinear(
            std::size_t input_features,
            std::size_t output_features,
            unsigned int seed = 42
        );

        CudaVariable forward(
            const CudaVariable& input
        ) const;

        CudaVariable& weights() noexcept;

        CudaVariable& bias() noexcept;

        const CudaVariable& weights() const noexcept;

        const CudaVariable& bias() const noexcept;

        void sgd_step(float learning_rate);

        std::size_t input_features() const noexcept;

        std::size_t output_features() const noexcept;

    private:
        std::size_t input_features_;
        std::size_t output_features_;

        CudaVariable weights_;
        CudaVariable bias_;
    };
}