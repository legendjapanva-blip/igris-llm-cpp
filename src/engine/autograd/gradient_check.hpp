#pragma once

#include "engine/autograd/variable.hpp"
#include "engine/tensor/tensor.hpp"

#include <cstddef>
#include <functional>

namespace igris::engine {

struct GradientCheckOptions {
    float epsilon = 0.001f;

    double absolute_tolerance = 0.001;
    double relative_tolerance = 0.01;
};

struct GradientCheckResult {
    bool passed = false;

    std::size_t checked_elements = 0;
    std::size_t failed_elements = 0;

    double max_absolute_error = 0.0;
    double max_relative_error = 0.0;
};

// The supplied function must return a scalar Variable.
//
// Gradient checking compares analytical gradients with
// numerical gradients calculated using central differences.
GradientCheckResult check_gradient(
    const Tensor& input,
    const std::function<Variable(const Variable&)>& function,
    const GradientCheckOptions& options = {}
);

}