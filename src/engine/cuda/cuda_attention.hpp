#pragma once

#include "engine/cuda/device_tensor.hpp"

namespace igris::cuda_backend
{
    struct CausalAttentionGradients
    {
        DeviceTensor query;
        DeviceTensor key;
        DeviceTensor value;
    };

    DeviceTensor causal_attention_forward(
        const DeviceTensor& query,
        const DeviceTensor& key,
        const DeviceTensor& value,
        std::size_t heads
    );

    CausalAttentionGradients causal_attention_backward(
        const DeviceTensor& query,
        const DeviceTensor& key,
        const DeviceTensor& value,
        const DeviceTensor& output_gradient,
        std::size_t heads
    );
}