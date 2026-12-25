#pragma once

#include "engine/cuda/cuda_autograd.hpp"
#include "language/transformer.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace igris::language
{
    class CudaTransformer
    {
    public:
        explicit CudaTransformer(Transformer& cpu_model);

        igris::cuda_backend::CudaVariable forward(
            std::span<const igris::tokenizer::TokenId> tokens
        ) const;

        std::vector<igris::cuda_backend::CudaVariable*>
        parameters();

        const TransformerConfig& config() const noexcept;

        void copy_to_cpu(Transformer& cpu_model) const;

        void sgd_step(float learning_rate);

    private:
        TransformerConfig config_;

        std::vector<igris::cuda_backend::CudaVariable>
            parameters_;
    };
}