#pragma once

#include "engine/autograd/variable.hpp"
#include "tokenizer/byte_tokenizer.hpp"

#include <cstddef>
#include <span>

namespace igris::model {

class Embedding {
public:
    Embedding(
        std::size_t vocabulary_size,
        std::size_t embedding_dimension,
        unsigned int seed = 42
    );

    igris::engine::Variable forward(
        std::span<const igris::tokenizer::TokenId> tokens
    ) const;

    std::size_t vocabulary_size() const;
    std::size_t embedding_dimension() const;

    igris::engine::Variable& weights();

    const igris::engine::Variable& weights() const;

private:
    std::size_t vocabulary_size_;
    std::size_t embedding_dimension_;

    igris::engine::Variable weights_;
};

}