#include "model/inference.hpp"

#include "engine/autograd/variable.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace igris::model {

using igris::engine::Tensor;
using igris::engine::Variable;

Tensor predict(
    const Sequential& model,
    const Tensor& input
) {
    if (input.size() == 0) {
        throw std::invalid_argument(
            "Inference input cannot be empty."
        );
    }

    for (std::size_t i = 0;
         i < input.size();
         ++i) {

        if (!std::isfinite(input[i])) {
            throw std::invalid_argument(
                "Inference input must contain finite values."
            );
        }
    }

    // Create an input Variable for the existing model.
    const Variable input_variable(input);

    // Forward propagation only.
    const Variable output =
        model.forward(input_variable);

    const Tensor& result =
        output.data();

    for (std::size_t i = 0;
         i < result.size();
         ++i) {

        if (!std::isfinite(result[i])) {
            throw std::runtime_error(
                "Inference produced a non-finite output."
            );
        }
    }

    // Return a copy independent of the temporary graph.
    return result;
}

std::vector<Tensor> predict_many(
    const Sequential& model,
    const std::vector<Tensor>& inputs
) {
    std::vector<Tensor> outputs;

    outputs.reserve(inputs.size());

    for (const Tensor& input : inputs) {
        outputs.push_back(
            predict(
                model,
                input
            )
        );
    }

    return outputs;
}

}