#pragma once

#include "model/layers/linear.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace igris::model {

// Supported Sequential layer types.
enum class LayerType {
    LINEAR,
    RELU,
    SIGMOID,
    SOFTMAX
};

// Describes one layer in a model architecture.
//
// Feature counts are used only by Linear layers.
struct LayerSpec {
    LayerType type = LayerType::RELU;

    std::size_t input_features = 0;
    std::size_t output_features = 0;
};

class Sequential {
public:
    Sequential& add_linear(
        std::size_t input_features,
        std::size_t output_features,
        unsigned int seed = 42
    );

    Sequential& add_relu();

    Sequential& add_sigmoid();

    Sequential& add_softmax();

    igris::engine::Variable forward(
        const igris::engine::Variable& input
    ) const;

    std::size_t layer_count() const;

    std::vector<igris::engine::Variable*> parameters();

    // Return the architecture in execution order.
    std::vector<LayerSpec> architecture() const;

private:
    struct Layer {
        LayerType type;

        std::unique_ptr<Linear> linear;
    };

    std::vector<Layer> layers_;
};

}