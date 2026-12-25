#pragma once

#include "engine/autograd/variable.hpp"
#include "model/layers/embedding.hpp"

#include <cstddef>
#include <iosfwd>
#include <span>
#include <vector>

namespace igris::language {

struct TransformerConfig {
    std::size_t context_length = 32;
    std::size_t model_dimension = 32;
    std::size_t heads = 4;
    std::size_t hidden_dimension = 64;
    std::size_t layers = 2;

    unsigned int seed = 42;
};

class Transformer {
public:
    explicit Transformer(
        const TransformerConfig& config = {}
    );

    igris::engine::Variable forward(
        std::span<const igris::tokenizer::TokenId> tokens
    ) const;

    std::vector<igris::engine::Variable*> parameters();

    const TransformerConfig& config() const;

    void save(std::ostream& output);

    static Transformer load(std::istream& input);

private:
    struct Block {
        igris::engine::Variable query;
        igris::engine::Variable key;
        igris::engine::Variable value;
        igris::engine::Variable attention_output;

        igris::engine::Variable feed_forward_in;
        igris::engine::Variable feed_forward_out;

        Block(
            std::size_t width,
            std::size_t hidden,
            unsigned int seed
        );
    };

    TransformerConfig config_;

    igris::model::Embedding token_embedding_;
    igris::model::Embedding position_embedding_;

    std::vector<Block> blocks_;

    igris::engine::Variable output_weights_;
};

}