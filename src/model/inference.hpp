#pragma once

#include "engine/tensor/tensor.hpp"
#include "model/sequential.hpp"

#include <vector>

namespace igris::model {

// Run inference on one input.
//
// The model parameters are left unchanged.
igris::engine::Tensor predict(
    const Sequential& model,
    const igris::engine::Tensor& input
);

// Run inference on multiple individual inputs.
std::vector<igris::engine::Tensor> predict_many(
    const Sequential& model,
    const std::vector<igris::engine::Tensor>& inputs
);

}