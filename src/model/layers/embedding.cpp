#include "model/layers/embedding.hpp"

#include <limits>
#include <random>
#include <stdexcept>

namespace igris::model {

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::tokenizer::TokenId;

namespace {

Tensor initialize_embeddings(
    std::size_t vocabulary_size,
    std::size_t embedding_dimension,
    unsigned int seed
) {
    if (vocabulary_size == 0 ||
        embedding_dimension == 0) {
        throw std::invalid_argument(
            "Embedding dimensions must be positive."
        );
    }

    // Token IDs use uint32_t.
    if (vocabulary_size - 1 >
        std::numeric_limits<TokenId>::max()) {
        throw std::invalid_argument(
            "Vocabulary exceeds the token ID range."
        );
    }

    Tensor weights({
        vocabulary_size,
        embedding_dimension
    });

    // Small, zero-mean initial embedding values.
    std::mt19937 generator(seed);

    std::normal_distribution<float> distribution(
        0.0f,
        0.02f
    );

    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = distribution(generator);
    }

    return weights;
}

}

Embedding::Embedding(
    std::size_t vocabulary_size,
    std::size_t embedding_dimension,
    unsigned int seed
)
    : vocabulary_size_(vocabulary_size),
      embedding_dimension_(embedding_dimension),
      weights_(
          initialize_embeddings(
              vocabulary_size,
              embedding_dimension,
              seed
          )
      ) {
}

Variable Embedding::forward(
    std::span<const TokenId> tokens
) const {
    return weights_.gather_rows(tokens);
}

std::size_t Embedding::vocabulary_size() const {
    return vocabulary_size_;
}

std::size_t Embedding::embedding_dimension() const {
    return embedding_dimension_;
}

Variable& Embedding::weights() {
    return weights_;
}

const Variable& Embedding::weights() const {
    return weights_;
}

}