#include "model/layers/linear.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace igris::model {

using igris::engine::Tensor;
using igris::engine::Variable;

namespace {

Tensor initialize_weights(
    std::size_t input_features,
    std::size_t output_features,
    unsigned int seed
) {
    if (input_features == 0 ||
        output_features == 0) {
        throw std::invalid_argument(
            "Linear layer dimensions must be greater than zero."
        );
    }

    Tensor weights({
        input_features,
        output_features
    });

    // Convert before adding to avoid integer overflow.
    const double fan_in =
        static_cast<double>(input_features);

    const double fan_out =
        static_cast<double>(output_features);

    // Xavier uniform initialization.
    const double limit_double =
        std::sqrt(6.0 / (fan_in + fan_out));

    const float limit =
        static_cast<float>(limit_double);

    std::mt19937 generator(seed);

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (std::size_t i = 0;
         i < weights.size();
         ++i) {
        weights[i] = distribution(generator);
    }

    return weights;
}

Tensor initialize_bias(
    std::size_t output_features
) {
    return Tensor(
        {1, output_features},
        0.0f
    );
}

}

Linear::Linear(
    std::size_t input_features,
    std::size_t output_features,
    unsigned int seed
)
    : input_features_(input_features),
      output_features_(output_features),
      weights_(
          initialize_weights(
              input_features,
              output_features,
              seed
          )
      ),
      bias_(
          initialize_bias(output_features)
      ) {
}

Variable Linear::forward(
    const Variable& input
) const {
    if (input.data().dimensions() != 2 ||
        input.data().shape()[0] != 1 ||
        input.data().shape()[1] != input_features_) {
        throw std::invalid_argument(
            "Linear input must have shape {1, input_features}."
        );
    }

    return matmul(input, weights_) + bias_;
}

const Variable& Linear::weights() const {
    return weights_;
}

const Variable& Linear::bias() const {
    return bias_;
}

Variable& Linear::weights() {
    return weights_;
}

Variable& Linear::bias() {
    return bias_;
}

}