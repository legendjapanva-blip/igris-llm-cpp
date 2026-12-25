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

    std::cout
        << "\n===== TRANSFORMER TESTS =====\n";

    // Layer normalization gradients.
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

    suite.check(
        norm_check.passed,
        "Layer normalization gradients"
    );

    // Causal attention gradients.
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

    const auto attention_check = check_gradient(
        q_data,
        [k_data, v_data](const Variable& q) {
            Variable k(k_data);
            Variable v(v_data);

            return Variable::causal_attention(
                q,
                k,
                v,
                2
            ).sum();
        }
    );

    suite.check(
        attention_check.passed,
        "Attention query gradients"
    );

    const auto key_check = check_gradient(
        k_data,
        [q_data, v_data](const Variable& k) {
            Variable q(q_data);
            Variable v(v_data);

            return Variable::causal_attention(
                q,
                k,
                v,
                1
            ).sum();
        }
    );

    suite.check(
        key_check.passed,
        "Attention key gradients"
    );

    const auto value_check = check_gradient(
        v_data,
        [q_data, k_data](const Variable& v) {
            Variable q(q_data);
            Variable k(k_data);

            return Variable::causal_attention(
                q,
                k,
                v,
                1
            ).sum();
        }
    );

    suite.check(
        value_check.passed,
        "Attention value gradients"
    );

    // Future values must not affect earlier outputs.
    Variable q(q_data);
    Variable k(k_data);
    Variable v(v_data);

    const auto first =
        Variable::causal_attention(q, k, v, 1);

    Tensor changed_values = v_data;

    changed_values[2] = 100.0f;
    changed_values[3] = -100.0f;

    Variable changed_v(changed_values);

    const auto second =
        Variable::causal_attention(
            q,
            k,
            changed_v,
            1
        );

    suite.check(
        first.data()[0] == second.data()[0] &&
        first.data()[1] == second.data()[1],
        "Causal attention ignores future values"
    );

    // Cross-entropy gradients.
    const std::vector<std::uint32_t> targets = {
        1, 2
    };

    const auto ce_check = check_gradient(
        input,
        [targets](const Variable& logits) {
            return logits.cross_entropy(targets);
        }
    );

    suite.check(
        ce_check.passed,
        "Cross-entropy gradients"
    );

    // Numerical stability.
    Tensor extreme({1, 3});

    extreme[0] = 1000.0f;
    extreme[1] = 1001.0f;
    extreme[2] = 999.0f;

    Variable extreme_logits(extreme);

    const std::vector<std::uint32_t> one_target = {
        1
    };

    const auto stable_loss =
        extreme_logits.cross_entropy(one_target);

    suite.check(
        std::isfinite(stable_loss.data()[0]),
        "Cross-entropy handles large logits"
    );

    // Small complete transformer.
    TransformerConfig config;

    config.context_length = 4;
    config.model_dimension = 8;
    config.heads = 2;
    config.hidden_dimension = 16;
    config.layers = 1;

    Transformer model(config);

    const std::vector<std::uint32_t> tokens = {
        75, 108, 100
    };

    const auto logits = model.forward(tokens);

    suite.check(
        logits.data().shape() ==
            std::vector<std::size_t>{3, 259},
        "Transformer output shape"
    );

    const std::vector<std::uint32_t> labels = {
        108, 100, 101
    };

    auto loss = logits.cross_entropy(labels);
    loss.backward();

    bool finite_gradients = true;

    for (const Variable* parameter : model.parameters()) {
        for (std::size_t i = 0;
             i < parameter->grad().size();
             ++i) {

            if (!std::isfinite(parameter->grad()[i])) {
                finite_gradients = false;
            }
        }
    }

    suite.check(
        finite_gradients,
        "Transformer gradients are finite"
    );

    // Checkpoint round trip.
    std::stringstream checkpoint;
    checkpoint.imbue(std::locale::classic());

    model.save(checkpoint);

    Transformer restored =
        Transformer::load(checkpoint);

    const auto restored_logits =
        restored.forward(tokens);

    bool matching = true;

    for (std::size_t i = 0;
         i < logits.data().size();
         ++i) {

        if (std::abs(
                logits.data()[i] -
                restored_logits.data()[i]
            ) > 0.000001f) {

            matching = false;
        }
    }

    suite.check(
        matching,
        "Transformer checkpoint round trip"
    );

    suite.check_throws<std::invalid_argument>(
        [] {
            TransformerConfig invalid;
            invalid.model_dimension = 7;
            invalid.heads = 2;

            Transformer model_invalid(invalid);
        },
        "Reject incompatible attention dimensions"
    );

    suite.check_throws<std::out_of_range>(
        [&] {
            const std::vector<std::uint32_t> invalid = {
                259
            };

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