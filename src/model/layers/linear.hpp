#pragma once

#include "engine/autograd/variable.hpp"

#include <cstddef>

namespace igris::model {

class Linear {
public:

    Linear(
        std::size_t input_features,
        std::size_t output_features,
        unsigned int seed = 42
    );

    igris::engine::Variable forward(
        const igris::engine::Variable& input
    ) const;

    // Mutable access
    igris::engine::Variable& weights();
    igris::engine::Variable& bias();

    // Read-only access
    const igris::engine::Variable& weights() const;
    const igris::engine::Variable& bias() const;

private:

    std::size_t input_features_;
    std::size_t output_features_;

    igris::engine::Variable weights_;
    igris::engine::Variable bias_;
};

}