#include "training/sgd.hpp"

#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace igris::training {

SGD::SGD(
    const std::vector<igris::engine::Variable*>& parameters,
    float learning_rate
)
    : parameters_(parameters),
      learning_rate_(learning_rate) {

    set_learning_rate(learning_rate);

    if (parameters_.empty()) {
        throw std::invalid_argument(
            "SGD requires at least one parameter."
        );
    }

    std::unordered_set<
        igris::engine::Variable*
    > seen;

    for (auto* parameter : parameters_) {
        if (parameter == nullptr) {
            throw std::invalid_argument(
                "SGD received a null parameter."
            );
        }

        if (!seen.insert(parameter).second) {
            throw std::invalid_argument(
                "SGD received a duplicate parameter."
            );
        }
    }
}

void SGD::step() {
    // Validate every update before changing any parameter.
    for (const auto* parameter : parameters_) {

        const auto& data = parameter->data();
        const auto& gradient = parameter->grad();

        if (data.shape() != gradient.shape()) {
            throw std::runtime_error(
                "Parameter and gradient shapes must match."
            );
        }

        for (std::size_t i = 0; i < data.size(); ++i) {

            if (!std::isfinite(data[i]) ||
                !std::isfinite(gradient[i])) {
                throw std::runtime_error(
                    "SGD received a non-finite parameter or gradient."
                );
            }

            const float change =
                learning_rate_ * gradient[i];

            const float updated =
                data[i] - change;

            if (!std::isfinite(change) ||
                !std::isfinite(updated)) {
                throw std::runtime_error(
                    "SGD update would produce a non-finite value."
                );
            }
        }
    }

    // All parameters passed validation.
    for (auto* parameter : parameters_) {
        parameter->update(learning_rate_);
    }
}

void SGD::set_learning_rate(
    float learning_rate
) {
    if (!std::isfinite(learning_rate) ||
        learning_rate <= 0.0f) {
        throw std::invalid_argument(
            "Learning rate must be finite and positive."
        );
    }

    learning_rate_ = learning_rate;
}

float SGD::learning_rate() const {
    return learning_rate_;
}

std::size_t SGD::parameter_count() const {
    return parameters_.size();
}

}