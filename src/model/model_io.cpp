#include "model/model_io.hpp"

#include "training/training_intelligence.hpp"

#include <charconv>
#include <istream>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace igris::model {

namespace {

std::string read_token(
    std::istream& input
) {
    std::string token;

    if (!(input >> token)) {
        throw std::runtime_error(
            "Incomplete model file."
        );
    }

    return token;
}

std::size_t read_size(
    std::istream& input
) {
    const std::string token =
        read_token(input);

    std::size_t value = 0;

    const char* begin = token.data();
    const char* end = begin + token.size();

    const auto result = std::from_chars(
        begin,
        end,
        value
    );

    if (result.ec != std::errc{} ||
        result.ptr != end) {
        throw std::runtime_error(
            "Invalid model dimension or count."
        );
    }

    return value;
}

const char* layer_name(
    LayerType type
) {
    switch (type) {
        case LayerType::LINEAR:
            return "LINEAR";

        case LayerType::RELU:
            return "RELU";

        case LayerType::SIGMOID:
            return "SIGMOID";

        case LayerType::SOFTMAX:
            return "SOFTMAX";
    }

    throw std::runtime_error(
        "Unsupported layer type."
    );
}

// Validate the complete architecture before allocating
// the model's parameter tensors.
void validate_architecture(
    const std::vector<LayerSpec>& layers,
    const ModelLoadLimits& limits
) {
    if (limits.max_layers == 0 ||
        limits.max_parameters == 0) {
        throw std::invalid_argument(
            "Model limits must be positive."
        );
    }

    if (layers.empty() ||
        layers.size() > limits.max_layers) {
        throw std::runtime_error(
            "Invalid model layer count."
        );
    }

    std::size_t parameter_count = 0;
    std::size_t current_features = 0;

    bool has_linear = false;
    bool previous_was_linear = false;

    for (const LayerSpec& layer : layers) {
        switch (layer.type) {
            case LayerType::LINEAR: {
                if (previous_was_linear) {
                    throw std::runtime_error(
                        "Consecutive Linear layers are unsupported."
                    );
                }

                const std::size_t input =
                    layer.input_features;

                const std::size_t output =
                    layer.output_features;

                if (input == 0 || output == 0) {
                    throw std::runtime_error(
                        "Linear dimensions must be positive."
                    );
                }

                if (has_linear &&
                    input != current_features) {
                    throw std::runtime_error(
                        "Linear layer dimensions do not match."
                    );
                }

                // Check the budget before multiplying.
                const std::size_t remaining =
                    limits.max_parameters -
                    parameter_count;

                if (output > remaining) {
                    throw std::runtime_error(
                        "Model exceeds parameter limit."
                    );
                }

                const std::size_t weight_budget =
                    remaining - output;

                if (input > weight_budget / output) {
                    throw std::runtime_error(
                        "Model exceeds parameter limit."
                    );
                }

                parameter_count +=
                    input * output + output;

                current_features = output;

                has_linear = true;
                previous_was_linear = true;

                break;
            }

            case LayerType::RELU:
            case LayerType::SIGMOID:
            case LayerType::SOFTMAX:
                previous_was_linear = false;
                break;

            default:
                throw std::runtime_error(
                    "Unsupported layer type."
                );
        }
    }

    if (!has_linear) {
        throw std::runtime_error(
            "Model must contain at least one Linear layer."
        );
    }
}

LayerSpec read_layer(
    std::istream& input
) {
    const std::string name =
        read_token(input);

    LayerSpec layer;

    if (name == "LINEAR") {
        layer.type = LayerType::LINEAR;

        layer.input_features =
            read_size(input);

        layer.output_features =
            read_size(input);

    } else if (name == "RELU") {
        layer.type = LayerType::RELU;

    } else if (name == "SIGMOID") {
        layer.type = LayerType::SIGMOID;

    } else if (name == "SOFTMAX") {
        layer.type = LayerType::SOFTMAX;

    } else {
        throw std::runtime_error(
            "Unknown model layer: " + name
        );
    }

    return layer;
}

void append_layer(
    Sequential& model,
    const LayerSpec& layer
) {
    switch (layer.type) {
        case LayerType::LINEAR:
            // Initialization is temporary.
            // Checkpoint values replace it during loading.
            model.add_linear(
                layer.input_features,
                layer.output_features,
                42
            );

            break;

        case LayerType::RELU:
            model.add_relu();
            break;

        case LayerType::SIGMOID:
            model.add_sigmoid();
            break;

        case LayerType::SOFTMAX:
            model.add_softmax();
            break;
    }
}

}

// --------------------------------------------------
// Save model
// --------------------------------------------------

void save_model(
    std::ostream& output,
    Sequential& model
) {
    const std::vector<LayerSpec> layers =
        model.architecture();

    ModelLoadLimits limits;

    // Saving does not impose the default loading limits.
    limits.max_layers =
        std::numeric_limits<std::size_t>::max();

    limits.max_parameters =
        std::numeric_limits<std::size_t>::max();

    validate_architecture(
        layers,
        limits
    );

    // Capture and validate parameter values first.
    const training::ModelCheckpoint checkpoint =
        training::capture_checkpoint(model);

    std::ostringstream buffer;

    buffer.imbue(
        std::locale::classic()
    );

    buffer
        << "IGRIS_N1_MODEL_V1\n"
        << layers.size()
        << '\n';

    for (const LayerSpec& layer : layers) {
        buffer << layer_name(layer.type);

        if (layer.type == LayerType::LINEAR) {
            buffer
                << ' ' << layer.input_features
                << ' ' << layer.output_features;
        }

        buffer << '\n';
    }

    // Reuse the existing parameter checkpoint format.
    training::save_checkpoint(
        buffer,
        checkpoint
    );

    if (!buffer) {
        throw std::runtime_error(
            "Failed to serialize model."
        );
    }

    output << buffer.str();

    if (!output) {
        throw std::runtime_error(
            "Failed to write model."
        );
    }
}

// --------------------------------------------------
// Load model
// --------------------------------------------------

Sequential load_model(
    std::istream& input,
    const ModelLoadLimits& limits
) {
    if (limits.max_layers == 0 ||
        limits.max_parameters == 0) {
        throw std::invalid_argument(
            "Model limits must be positive."
        );
    }

    const std::string version =
        read_token(input);

    if (version != "IGRIS_N1_MODEL_V1") {
        throw std::runtime_error(
            "Invalid model file header."
        );
    }

    const std::size_t layer_count =
        read_size(input);

    if (layer_count == 0 ||
        layer_count > limits.max_layers) {
        throw std::runtime_error(
            "Invalid model layer count."
        );
    }

    std::vector<LayerSpec> layers;

    layers.reserve(layer_count);

    for (std::size_t i = 0;
         i < layer_count;
         ++i) {

        layers.push_back(
            read_layer(input)
        );
    }

    validate_architecture(
        layers,
        limits
    );

    // Reconstruct the architecture.
    Sequential model;

    for (const LayerSpec& layer : layers) {
        append_layer(
            model,
            layer
        );
    }

    // Read parameters and verify their shapes.
    const training::ModelCheckpoint checkpoint =
        training::load_checkpoint(
            input,
            model
        );

    // Replace temporary initialization with saved values.
    training::restore_checkpoint(
        model,
        checkpoint
    );

    return model;
}

}