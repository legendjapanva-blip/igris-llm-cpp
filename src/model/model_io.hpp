#pragma once

#include "model/sequential.hpp"

#include <cstddef>
#include <iosfwd>

namespace igris::model {

// Limits applied when reconstructing a model.
struct ModelLoadLimits {
    std::size_t max_layers = 256;

    // Includes weights and biases.
    std::size_t max_parameters = 10000000;
};

// Save architecture and trained parameters.
void save_model(
    std::ostream& output,
    Sequential& model
);

// Reconstruct a model and restore its parameters.
//
// The input stream should use the classic C++ locale.
Sequential load_model(
    std::istream& input,
    const ModelLoadLimits& limits = {}
);

}