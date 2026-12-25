#include "model/sequential.hpp"

#include <stdexcept>
#include <utility>

namespace igris::model {

Sequential& Sequential::add_linear(
    std::size_t input_features,
    std::size_t output_features,
    unsigned int seed
) {
    if (!layers_.empty() &&
        layers_.back().type == LayerType::LINEAR) {
        throw std::logic_error(
            "Consecutive Linear layers require an activation "
            "or explicit separation."
        );
    }

    Layer layer;

    layer.type = LayerType::LINEAR;

    layer.linear = std::make_unique<Linear>(
        input_features,
        output_features,
        seed
    );

    layers_.push_back(std::move(layer));

    return *this;
}

Sequential& Sequential::add_relu() {
    layers_.push_back({
        LayerType::RELU,
        nullptr
    });

    return *this;
}

Sequential& Sequential::add_sigmoid() {
    layers_.push_back({
        LayerType::SIGMOID,
        nullptr
    });

    return *this;
}

Sequential& Sequential::add_softmax() {
    layers_.push_back({
        LayerType::SOFTMAX,
        nullptr
    });

    return *this;
}

igris::engine::Variable Sequential::forward(
    const igris::engine::Variable& input
) const {
    if (layers_.empty()) {
        throw std::logic_error(
            "Cannot execute an empty Sequential network."
        );
    }

    igris::engine::Variable result = input;

    for (const auto& layer : layers_) {
        switch (layer.type) {
            case LayerType::LINEAR:
                result = layer.linear->forward(result);
                break;

            case LayerType::RELU:
                result = result.relu();
                break;

            case LayerType::SIGMOID:
                result = result.sigmoid();
                break;

            case LayerType::SOFTMAX:
                result = result.softmax();
                break;
        }
    }

    return result;
}

std::size_t Sequential::layer_count() const {
    return layers_.size();
}

std::vector<igris::engine::Variable*>
Sequential::parameters() {
    std::vector<igris::engine::Variable*> result;

    for (auto& layer : layers_) {
        if (layer.type == LayerType::LINEAR) {
            result.push_back(
                &layer.linear->weights()
            );

            result.push_back(
                &layer.linear->bias()
            );
        }
    }

    return result;
}

// Return a description of each layer.
std::vector<LayerSpec>
Sequential::architecture() const {
    std::vector<LayerSpec> result;

    result.reserve(layers_.size());

    for (const auto& layer : layers_) {
        LayerSpec spec;

        spec.type = layer.type;

        if (layer.type == LayerType::LINEAR) {
            const auto& shape =
                layer.linear->weights().data().shape();

            spec.input_features = shape.at(0);
            spec.output_features = shape.at(1);
        }

        result.push_back(spec);
    }

    return result;
}

}