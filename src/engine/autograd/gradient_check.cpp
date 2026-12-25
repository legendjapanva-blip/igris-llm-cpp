#include "engine/autograd/gradient_check.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace igris::engine {

namespace {

float evaluate_scalar(
    const Tensor& input,
    const std::function<Variable(const Variable&)>& function
) {
    Variable variable(input);

    const Variable result = function(variable);

    if (result.data().size() != 1) {
        throw std::invalid_argument(
            "Gradient check requires a scalar output."
        );
    }

    const float value = result.data()[0];

    if (!std::isfinite(value)) {
        throw std::runtime_error(
            "Gradient check encountered a non-finite output."
        );
    }

    return value;
}

void validate_options(
    const GradientCheckOptions& options
) {
    if (!std::isfinite(options.epsilon) ||
        options.epsilon <= 0.0f) {
        throw std::invalid_argument(
            "Gradient check epsilon must be finite and positive."
        );
    }

    if (!std::isfinite(options.absolute_tolerance) ||
        options.absolute_tolerance < 0.0) {
        throw std::invalid_argument(
            "Absolute tolerance must be finite and non-negative."
        );
    }

    if (!std::isfinite(options.relative_tolerance) ||
        options.relative_tolerance < 0.0) {
        throw std::invalid_argument(
            "Relative tolerance must be finite and non-negative."
        );
    }
}

}

GradientCheckResult check_gradient(
    const Tensor& input,
    const std::function<Variable(const Variable&)>& function,
    const GradientCheckOptions& options
) {
    validate_options(options);

    if (input.size() == 0) {
        throw std::invalid_argument(
            "Gradient check requires a non-empty input."
        );
    }

    if (!function) {
        throw std::invalid_argument(
            "Gradient check requires a function."
        );
    }

    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(input[i])) {
            throw std::invalid_argument(
                "Gradient check input must contain finite values."
            );
        }
    }

    // Calculate analytical gradients using autograd.
    Variable analytical_input(input);

    Variable analytical_output =
        function(analytical_input);

    if (analytical_output.data().size() != 1) {
        throw std::invalid_argument(
            "Gradient check requires a scalar output."
        );
    }

    if (!std::isfinite(analytical_output.data()[0])) {
        throw std::runtime_error(
            "Analytical output is non-finite."
        );
    }

    analytical_output.backward();

    GradientCheckResult result;

    result.checked_elements = input.size();

    // Calculate numerical gradients.
    for (std::size_t i = 0; i < input.size(); ++i) {
        Tensor positive = input;
        Tensor negative = input;

        positive[i] += options.epsilon;
        negative[i] -= options.epsilon;

        if (!std::isfinite(positive[i]) ||
            !std::isfinite(negative[i]) ||
            positive[i] == input[i] ||
            negative[i] == input[i]) {
            throw std::invalid_argument(
                "Epsilon cannot produce valid perturbations "
                "for this input."
            );
        }

        const double upper =
            evaluate_scalar(positive, function);

        const double lower =
            evaluate_scalar(negative, function);

        // Use the actual representable perturbation.
        const double distance =
            static_cast<double>(positive[i]) -
            static_cast<double>(negative[i]);

        const double numerical =
            (upper - lower) / distance;

        const double analytical =
            analytical_input.grad()[i];

        if (!std::isfinite(analytical) ||
            !std::isfinite(numerical)) {
            throw std::runtime_error(
                "Gradient check encountered a non-finite gradient."
            );
        }

        const double absolute_error =
            std::abs(analytical - numerical);

        const double scale =
            std::max(
                std::abs(analytical),
                std::abs(numerical)
            );

        const double relative_error =
            scale > 0.0
                ? absolute_error / scale
                : 0.0;

        result.max_absolute_error =
            std::max(
                result.max_absolute_error,
                absolute_error
            );

        result.max_relative_error =
            std::max(
                result.max_relative_error,
                relative_error
            );

        const double allowed_error =
            options.absolute_tolerance +
            options.relative_tolerance * scale;

        if (absolute_error > allowed_error) {
            ++result.failed_elements;
        }
    }

    result.passed =
        result.failed_elements == 0;

    return result;
}

}