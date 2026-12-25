#include "test_utils.hpp"

#include "engine/autograd/gradient_check.hpp"
#include "engine/autograd/variable.hpp"
#include "language/transformer.hpp"

#include <cmath>
#include <cstdint>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <vector>

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::engine::check_gradient;
using igris::language::Transformer;
using igris::language::TransformerConfig;

bool run_transformer_tests() {
    TestSuite suite;

    std::cout << "\n===== TRANSFORMER TESTS =====\n";

    Tensor input({2, 3});
    input[0] = 0.2f;
    input[1] = -0.4f;
    input[2] = 0.8f;
    input[3] = 0.5f;
    input[4] = 0.1f;
    input[5] = -0.3f;

    Tensor weights({2, 3});
    weights[0] = 0.5f;
    weights[1] = 0.2f;
    weights[2] = -0.3f;
    weights[3] = -0.1f;
    weights[4] = 0.7f;
    weights[5] = 0.4f;

    const auto norm_check = check_gradient(
        input,
        [weights](const Variable& x) {
            Variable w(weights);
            return (x.layer_norm() * w).sum();
        }
    );

    suite.check(norm_check.passed, "Layer normalization gradients");

    const std::vector<std::uint32_t> targets = {1, 2};

    const auto ce_check = check_gradient(
        input,
        [targets](const Variable& x) {
            return x.cross_entropy(targets);
        }
    );

    suite.check(ce_check.passed, "Cross-entropy gradients");

    Tensor q_data({2, 2});
    Tensor k_data({2, 2});
    Tensor v_data({2, 2});

    q_data[0] = 0.2f;
    q_data[1] = 0.4f;
    q_data[2] = -0.1f;
    q_data[3] = 0.3f;

    k_data[0] = 0.3f;
    k_data[1] = -0.2f;
    k_data[2] = 0.5f;
    k_data[3] = 0.1f;

    v_data[0] = 0.7f;
    v_data[1] = -0.4f;
    v_data[2] = 0.2f;
    v_data[3] = 0.6f;

    const auto query_check = check_gradient(
        q_data,
        [k_data, v_data](const Variable& q) {
            Variable k(k_data);
            Variable v(v_data);
            return Variable::causal_attention(q, k, v, 1).sum();
        }
    );

    suite.check(query_check.passed, "Attention query gradients");

    const auto key_check = check_gradient(
        k_data,
        [q_data, v_data](const Variable& k) {
            Variable q(q_data);
            Variable v(v_data);
            return Variable::causal_attention(q, k, v, 1).sum();
        }
    );

    suite.check(key_check.passed, "Attention key gradients");

    const auto value_check = check_gradient(
        v_data,
        [q_data, k_data](const Variable& v) {
            Variable q(q_data);
            Variable k(k_data);
            return Variable::causal_attention(q, k, v, 1).sum();
        }
    );

    suite.check(value_check.passed, "Attention value gradients");

    Variable q(q_data);
    Variable k(k_data);
    Variable v(v_data);

    const auto original = Variable::causal_attention(q, k, v, 2);

    Tensor changed = v_data;
    changed[2] = 100.0f;
    changed[3] = -100.0f;

    Variable future(changed);
    const auto modified =
        Variable::causal_attention(q, k, future, 2);

    suite.check(
        original.data()[0] == modified.data()[0] &&
        original.data()[1] == modified.data()[1],
        "Attention ignores future values"
    );

    TransformerConfig config;
    config.context_length = 4;
    config.model_dimension = 8;
    config.heads = 2;
    config.hidden_dimension = 16;
    config.layers = 1;

    Transformer model(config);

    const std::vector<std::uint32_t> tokens = {75, 108, 100};
    const std::vector<std::uint32_t> labels = {108, 100, 101};

    auto logits = model.forward(tokens);

    suite.check(
        logits.data().shape() == std::vector<std::size_t>{3, 259},
        "Transformer output shape"
    );

    auto loss = logits.cross_entropy(labels);
    loss.backward();

    bool finite = true;

    for (const auto* parameter : model.parameters()) {
        for (std::size_t i = 0; i < parameter->grad().size(); ++i) {
            if (!std::isfinite(parameter->grad()[i])) {
                finite = false;
            }
        }
    }

    suite.check(finite, "Transformer gradients are finite");

    std::stringstream checkpoint;
    checkpoint.imbue(std::locale::classic());

    model.save(checkpoint);

    Transformer restored = Transformer::load(checkpoint);
    const auto restored_logits = restored.forward(tokens);

    bool matching =
        logits.data().shape() == restored_logits.data().shape();

    for (std::size_t i = 0; matching && i < logits.data().size(); ++i) {
        if (!std::isfinite(restored_logits.data()[i]) ||
            std::abs(logits.data()[i] - restored_logits.data()[i]) > 0.000001f) {
            matching = false;
        }
    }

    suite.check(matching, "Checkpoint round trip");

    suite.check_throws<std::invalid_argument>(
        [] {
            TransformerConfig invalid;
            invalid.model_dimension = 7;
            invalid.heads = 2;
            Transformer model_invalid(invalid);
        },
        "Reject incompatible head dimensions"
    );

    suite.check_throws<std::out_of_range>(
        [&] {
            const std::vector<std::uint32_t> invalid = {259};
            model.forward(invalid);
        },
        "Reject invalid token IDs"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            const std::vector<std::uint32_t> empty;
            model.forward(empty);
        },
        "Reject empty context"
    );

    suite.summary();
    return suite.passed();
}