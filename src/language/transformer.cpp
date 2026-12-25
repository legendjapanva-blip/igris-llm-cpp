#include "language/transformer.hpp"

#include "tokenizer/byte_tokenizer.hpp"
#include "training/training_intelligence.hpp"

#include <cmath>
#include <cstdint>
#include <istream>
#include <locale>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace igris::language {

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::tokenizer::ByteTokenizer;
using igris::tokenizer::TokenId;

namespace {

TransformerConfig validate_config(
    TransformerConfig config
) {
    if (config.context_length < 2 ||
        config.context_length > 512) {
        throw std::invalid_argument(
            "Context length must be between 2 and 512."
        );
    }

    if (config.model_dimension < 2 ||
        config.model_dimension > 640 ||
        config.heads == 0 ||
        config.model_dimension % config.heads != 0 ||
        config.heads > 16) {
        throw std::invalid_argument(
            "Invalid transformer dimensions or head count."
        );
    }

    if (config.hidden_dimension < 2 ||
        config.hidden_dimension > 2560 ||
        config.layers == 0 ||
        config.layers > 12) {
        throw std::invalid_argument(
            "Invalid hidden dimension or layer count."
        );
    }

    return config;
}

Tensor initialize_weight(
    std::size_t input,
    std::size_t output,
    unsigned int seed
) {
    Tensor weights({input, output});

    const float limit = static_cast<float>(
        std::sqrt(
            6.0 /
            (
                static_cast<double>(input) +
                static_cast<double>(output)
            )
        )
    );

    std::mt19937 generator(seed);

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = distribution(generator);
    }

    return weights;
}

}

Transformer::Block::Block(
    std::size_t width,
    std::size_t hidden,
    unsigned int seed
)
    : query(initialize_weight(width, width, seed)),
      key(initialize_weight(width, width, seed + 1)),
      value(initialize_weight(width, width, seed + 2)),
      attention_output(
          initialize_weight(width, width, seed + 3)
      ),
      feed_forward_in(
          initialize_weight(width, hidden, seed + 4)
      ),
      feed_forward_out(
          initialize_weight(hidden, width, seed + 5)
      ) {
}

Transformer::Transformer(
    const TransformerConfig& config
)
    : config_(validate_config(config)),
      token_embedding_(
          ByteTokenizer::VOCAB_SIZE,
          config_.model_dimension,
          config_.seed
      ),
      position_embedding_(
          config_.context_length,
          config_.model_dimension,
          config_.seed + 1
      ),
      output_weights_(
          initialize_weight(
              config_.model_dimension,
              ByteTokenizer::VOCAB_SIZE,
              config_.seed + 2
          )
      ) {
    blocks_.reserve(config_.layers);

    for (std::size_t i = 0; i < config_.layers; ++i) {
        const unsigned int seed =
            config_.seed +
            100u +
            static_cast<unsigned int>(i * 10);

        blocks_.emplace_back(
            config_.model_dimension,
            config_.hidden_dimension,
            seed
        );
    }
}

Variable Transformer::forward(
    std::span<const TokenId> tokens
) const {
    if (tokens.empty() ||
        tokens.size() > config_.context_length) {
        throw std::invalid_argument(
            "Token sequence must fit the context length."
        );
    }

    std::vector<TokenId> positions(tokens.size());

    for (std::size_t i = 0; i < positions.size(); ++i) {
        positions[i] = static_cast<TokenId>(i);
    }

    Variable x =
        token_embedding_.forward(tokens) +
        position_embedding_.forward(positions);

    for (const Block& block : blocks_) {
        Variable normalized = x.layer_norm();

        Variable q = matmul(normalized, block.query);
        Variable k = matmul(normalized, block.key);
        Variable v = matmul(normalized, block.value);

        Variable attended =
            Variable::causal_attention(
                q,
                k,
                v,
                config_.heads
            );

        x = x + matmul(
            attended,
            block.attention_output
        );

        Variable feed_input = x.layer_norm();

        Variable hidden =
            matmul(
                feed_input,
                block.feed_forward_in
            ).relu();

        x = x + matmul(
            hidden,
            block.feed_forward_out
        );
    }

    return matmul(
        x.layer_norm(),
        output_weights_
    );
}

std::vector<Variable*> Transformer::parameters() {
    std::vector<Variable*> result;

    result.push_back(&token_embedding_.weights());
    result.push_back(&position_embedding_.weights());

    for (Block& block : blocks_) {
        result.push_back(&block.query);
        result.push_back(&block.key);
        result.push_back(&block.value);
        result.push_back(&block.attention_output);
        result.push_back(&block.feed_forward_in);
        result.push_back(&block.feed_forward_out);
    }

    result.push_back(&output_weights_);

    return result;
}

const TransformerConfig& Transformer::config() const {
    return config_;
}

void Transformer::save(std::ostream& output) {
    igris::training::ModelCheckpoint checkpoint;

    for (const Variable* parameter : parameters()) {
        checkpoint.parameters.push_back(
            parameter->data()
        );
    }

    output << "IGRIS_TRANSFORMER_V1\n"
           << config_.context_length << ' '
           << config_.model_dimension << ' '
           << config_.heads << ' '
           << config_.hidden_dimension << ' '
           << config_.layers << ' '
           << config_.seed << '\n';

    igris::training::save_checkpoint(
        output,
        checkpoint
    );

    if (!output) {
        throw std::runtime_error(
            "Failed to save transformer."
        );
    }
}

Transformer Transformer::load(std::istream& input) {
    std::string header;

    if (!(input >> header) ||
        header != "IGRIS_TRANSFORMER_V1") {
        throw std::runtime_error(
            "Invalid transformer header."
        );
    }

    TransformerConfig config;

    if (!(input >>
          config.context_length >>
          config.model_dimension >>
          config.heads >>
          config.hidden_dimension >>
          config.layers >>
          config.seed)) {

        throw std::runtime_error(
            "Invalid transformer configuration."
        );
    }

    // Constructor validates dimensions before allocation.
    Transformer model(config);

    const auto parameters = model.parameters();

    if (!(input >> header) ||
        header != "IGRIS_N1_CHECKPOINT_V1") {
        throw std::runtime_error(
            "Invalid transformer checkpoint header."
        );
    }

    std::size_t count = 0;

    if (!(input >> count) || count != parameters.size()) {
        throw std::runtime_error(
            "Transformer parameter count mismatch."
        );
    }

    std::vector<Variable> replacements;
    replacements.reserve(count);

    for (const Variable* parameter : parameters) {
        const auto& shape = parameter->data().shape();

        std::size_t rank = 0;

        if (!(input >> rank) || rank != shape.size()) {
            throw std::runtime_error(
                "Transformer parameter rank mismatch."
            );
        }

        for (const std::size_t expected : shape) {
            std::size_t actual = 0;

            if (!(input >> actual) || actual != expected) {
                throw std::runtime_error(
                    "Transformer parameter shape mismatch."
                );
            }
        }

        Tensor tensor(shape);

        for (std::size_t i = 0; i < tensor.size(); ++i) {
            if (!(input >> tensor[i]) ||
                !std::isfinite(tensor[i])) {
                throw std::runtime_error(
                    "Invalid transformer parameter value."
                );
            }
        }

        replacements.emplace_back(tensor);
    }

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        *parameters[i] = std::move(replacements[i]);
    }

    return model;
}

}