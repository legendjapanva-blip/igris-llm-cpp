#include "test_utils.hpp"

#include "engine/autograd/gradient_check.hpp"
#include "engine/autograd/variable.hpp"
#include "model/layers/embedding.hpp"
#include "tokenizer/byte_tokenizer.hpp"
#include "training/sgd.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::engine::check_gradient;

using igris::model::Embedding;

using igris::tokenizer::ByteTokenizer;
using igris::tokenizer::TokenId;

using igris::training::SGD;

bool run_embedding_tests() {
    TestSuite suite;

    std::cout << "\n===== EMBEDDING TESTS =====\n";

    // Test 1: Known lookup values.
    Tensor matrix({3, 2});

    matrix[0] = 1.0f;
    matrix[1] = 2.0f;

    matrix[2] = 3.0f;
    matrix[3] = 4.0f;

    matrix[4] = 5.0f;
    matrix[5] = 6.0f;

    Variable weights(matrix);

    const std::vector<TokenId> ids = {
        2, 0, 2
    };

    Variable gathered = weights.gather_rows(ids);

    suite.check(
        gathered.data().shape() ==
            std::vector<std::size_t>{3, 2},
        "Gather output shape"
    );

    suite.check(
        gathered.data()[0] == 5.0f &&
        gathered.data()[1] == 6.0f &&
        gathered.data()[2] == 1.0f &&
        gathered.data()[3] == 2.0f &&
        gathered.data()[4] == 5.0f &&
        gathered.data()[5] == 6.0f,
        "Gather selects the correct rows"
    );

    // Test 2: Repeated token gradients.
    Variable loss = gathered.sum();

    loss.backward();

    suite.check(
        weights.grad()[0] == 1.0f &&
        weights.grad()[1] == 1.0f &&
        weights.grad()[2] == 0.0f &&
        weights.grad()[3] == 0.0f &&
        weights.grad()[4] == 2.0f &&
        weights.grad()[5] == 2.0f,
        "Repeated rows accumulate gradients"
    );

    // Backward resets gradients for the graph.
    loss.backward();

    suite.check(
        weights.grad()[4] == 2.0f &&
        weights.grad()[5] == 2.0f,
        "Repeated backward resets gradients"
    );

    // Test 3: Gradients from separate lookups.
    const std::vector<TokenId> first_ids = {0, 1};
    const std::vector<TokenId> second_ids = {1, 2};

    Variable combined =
        weights.gather_rows(first_ids).sum() +
        weights.gather_rows(second_ids).sum();

    combined.backward();

    suite.check(
        weights.grad()[0] == 1.0f &&
        weights.grad()[2] == 2.0f &&
        weights.grad()[4] == 1.0f,
        "Separate lookups accumulate into shared weights"
    );

    // Test 4: Numerical gradient checking.
    const auto gradient_result = check_gradient(
        matrix,
        [ids](const Variable& input) {
            Variable rows = input.gather_rows(ids);

            return (rows * rows).sum();
        }
    );

    suite.check(
        gradient_result.passed,
        "Gather gradients pass numerical checking"
    );

    // Test 5: Initialization.
    Embedding first(259, 8, 42);
    Embedding second(259, 8, 42);

    suite.check(
        first.vocabulary_size() == 259 &&
        first.embedding_dimension() == 8,
        "Embedding dimensions are correct"
    );

    suite.check(
        first.weights().data().shape() ==
            std::vector<std::size_t>{259, 8},
        "Embedding weight shape"
    );

    bool deterministic = true;

    for (std::size_t i = 0;
         i < first.weights().data().size();
         ++i) {

        if (first.weights().data()[i] !=
            second.weights().data()[i]) {
            deterministic = false;
            break;
        }
    }

    suite.check(
        deterministic,
        "Same seed produces identical embeddings"
    );

    // Test 6: Tokenizer integration.
    ByteTokenizer tokenizer;

    const auto tokens = tokenizer.encode("Hi");

    Variable embeddings = first.forward(tokens);

    suite.check(
        embeddings.data().shape() ==
            std::vector<std::size_t>{2, 8},
        "Tokenizer IDs produce sequence embeddings"
    );

    // Test 7: SGD updates the embedding weights.
    const float original = first.weights().data()[0];

    const std::vector<TokenId> repeated_ids = {
        0, 0
    };

    Variable repeated_loss =
        first.forward(repeated_ids).sum();

    repeated_loss.backward();

    suite.check(
        first.weights().grad()[0] == 2.0f,
        "Embedding receives repeated-token gradients"
    );

    SGD optimizer({&first.weights()}, 0.1f);

    optimizer.step();

    suite.check(
        std::abs(
            first.weights().data()[0] -
            (original - 0.2f)
        ) < 0.00001f,
        "SGD updates embedding weights"
    );

    // Test 8: Invalid dimensions.
    suite.check_throws<std::invalid_argument>(
        [] {
            Embedding invalid(0, 8);
        },
        "Reject zero vocabulary size"
    );

    suite.check_throws<std::invalid_argument>(
        [] {
            Embedding invalid(259, 0);
        },
        "Reject zero embedding dimension"
    );

    // Test 9: Invalid indices.
    suite.check_throws<std::out_of_range>(
        [&] {
            const std::vector<TokenId> invalid = {259};
            first.forward(invalid);
        },
        "Reject token IDs outside vocabulary"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            const std::vector<TokenId> empty;
            first.forward(empty);
        },
        "Reject empty token sequences"
    );

    suite.check_throws<std::invalid_argument>(
        [] {
            Variable vector(Tensor({3}, 1.0f));

            const std::vector<std::uint32_t> rows = {0};

            vector.gather_rows(rows);
        },
        "Gather rejects non-matrix input"
    );

    suite.summary();

    return suite.passed();
}