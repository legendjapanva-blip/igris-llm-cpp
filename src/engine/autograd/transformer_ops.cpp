#include "engine/autograd/variable.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace igris::engine {

Variable Variable::layer_norm(float epsilon) const {
    if (data().dimensions() != 2) {
        throw std::invalid_argument(
            "Layer normalization requires a matrix."
        );
    }

    if (!std::isfinite(epsilon) || epsilon <= 0.0f) {
        throw std::invalid_argument(
            "Normalization epsilon must be positive."
        );
    }

    const std::size_t rows = data().shape()[0];
    const std::size_t width = data().shape()[1];

    Tensor normalized({rows, width});
    std::vector<double> inverse_std(rows);

    for (std::size_t row = 0; row < rows; ++row) {
        double mean = 0.0;

        for (std::size_t col = 0; col < width; ++col) {
            mean += data()[row * width + col];
        }

        mean /= static_cast<double>(width);

        double variance = 0.0;

        for (std::size_t col = 0; col < width; ++col) {
            const double difference =
                data()[row * width + col] - mean;

            variance += difference * difference;
        }

        variance /= static_cast<double>(width);

        inverse_std[row] =
            1.0 / std::sqrt(variance + epsilon);

        if (!std::isfinite(inverse_std[row])) {
            throw std::runtime_error(
                "Non-finite normalization input."
            );
        }

        for (std::size_t col = 0; col < width; ++col) {
            const std::size_t i = row * width + col;

            normalized[i] = static_cast<float>(
                (data()[i] - mean) * inverse_std[row]
            );
        }
    }

    auto node = std::make_shared<Node>();

    node->data = normalized;
    node->grad = Tensor({rows, width}, 0.0f);
    node->operation = Operation::CUSTOM;
    node->left = node_;

    auto parent = node_;

    node->custom_backward = [
        parent,
        normalized = std::move(normalized),
        inverse_std = std::move(inverse_std),
        rows,
        width
    ](const Tensor& gradient) {
        for (std::size_t row = 0; row < rows; ++row) {
            double mean_gradient = 0.0;
            double mean_gradient_y = 0.0;

            for (std::size_t col = 0;
                 col < width;
                 ++col) {

                const std::size_t i = row * width + col;

                mean_gradient += gradient[i];

                mean_gradient_y +=
                    static_cast<double>(gradient[i]) *
                    normalized[i];
            }

            mean_gradient /= static_cast<double>(width);
            mean_gradient_y /= static_cast<double>(width);

            for (std::size_t col = 0;
                 col < width;
                 ++col) {

                const std::size_t i = row * width + col;

                const double dx =
                    inverse_std[row] *
                    (
                        gradient[i] -
                        mean_gradient -
                        normalized[i] * mean_gradient_y
                    );

                parent->grad[i] += static_cast<float>(dx);
            }
        }
    };

    return Variable(node);
}

Variable Variable::causal_attention(
    const Variable& query,
    const Variable& key,
    const Variable& value,
    std::size_t heads
) {
    const auto& shape = query.data().shape();

    if (query.data().dimensions() != 2 ||
        key.data().shape() != shape ||
        value.data().shape() != shape) {
        throw std::invalid_argument(
            "Attention requires matching matrices."
        );
    }

    const std::size_t length = shape[0];
    const std::size_t width = shape[1];

    if (heads == 0 || width % heads != 0) {
        throw std::invalid_argument(
            "Attention width must be divisible by heads."
        );
    }

    const std::size_t head_width = width / heads;

    const double scale =
        1.0 / std::sqrt(static_cast<double>(head_width));

    Tensor probabilities({heads, length, length}, 0.0f);
    Tensor output({length, width}, 0.0f);

    std::vector<double> scores(length);

    for (std::size_t head = 0; head < heads; ++head) {
        const std::size_t feature_offset =
            head * head_width;

        for (std::size_t row = 0; row < length; ++row) {
            double maximum =
                -std::numeric_limits<double>::infinity();

            // Only positions up to the current position
            // are visible.
            for (std::size_t col = 0; col <= row; ++col) {
                double dot = 0.0;

                for (std::size_t d = 0;
                     d < head_width;
                     ++d) {

                    const std::size_t feature =
                        feature_offset + d;

                    dot +=
                        static_cast<double>(
                            query.data()[row * width + feature]
                        ) *
                        key.data()[col * width + feature];
                }

                scores[col] = dot * scale;

                if (!std::isfinite(scores[col])) {
                    throw std::runtime_error(
                        "Non-finite attention score."
                    );
                }

                maximum = std::max(maximum, scores[col]);
            }

            double denominator = 0.0;

            for (std::size_t col = 0; col <= row; ++col) {
                scores[col] = std::exp(
                    scores[col] - maximum
                );

                denominator += scores[col];
            }

            for (std::size_t col = 0; col <= row; ++col) {
                const float probability =
                    static_cast<float>(
                        scores[col] / denominator
                    );

                probabilities[
                    (head * length + row) * length + col
                ] = probability;

                for (std::size_t d = 0;
                     d < head_width;
                     ++d) {

                    const std::size_t feature =
                        feature_offset + d;

                    output[row * width + feature] +=
                        probability *
                        value.data()[col * width + feature];
                }
            }
        }
    }

    auto node = std::make_shared<Node>();

    node->data = std::move(output);
    node->grad = Tensor({length, width}, 0.0f);

    node->operation = Operation::CUSTOM;
    node->left = query.node_;
    node->right = key.node_;
    node->third = value.node_;

    auto q = query.node_;
    auto k = key.node_;
    auto v = value.node_;

    node->custom_backward = [
        q,
        k,
        v,
        probabilities = std::move(probabilities),
        length,
        width,
        heads,
        head_width,
        scale
    ](const Tensor& gradient) {
        std::vector<double> probability_grad(length);

        for (std::size_t head = 0; head < heads; ++head) {
            const std::size_t feature_offset =
                head * head_width;

            for (std::size_t row = 0; row < length; ++row) {
                double weighted_sum = 0.0;

                for (std::size_t col = 0;
                     col <= row;
                     ++col) {

                    const float probability =
                        probabilities[
                            (head * length + row) *
                            length + col
                        ];

                    double dp = 0.0;

                    for (std::size_t d = 0;
                         d < head_width;
                         ++d) {

                        const std::size_t feature =
                            feature_offset + d;

                        const float dy =
                            gradient[row * width + feature];

                        dp +=
                            static_cast<double>(dy) *
                            v->data[col * width + feature];

                        v->grad[col * width + feature] +=
                            probability * dy;
                    }

                    probability_grad[col] = dp;
                    weighted_sum += probability * dp;
                }

                for (std::size_t col = 0;
                     col <= row;
                     ++col) {

                    const double probability =
                        probabilities[
                            (head * length + row) *
                            length + col
                        ];

                    // Softmax derivative followed by
                    // attention score scaling.
                    const double ds =
                        probability *
                        (probability_grad[col] - weighted_sum) *
                        scale;

                    for (std::size_t d = 0;
                         d < head_width;
                         ++d) {

                        const std::size_t feature =
                            feature_offset + d;

                        q->grad[row * width + feature] +=
                            static_cast<float>(
                                ds * k->data[
                                    col * width + feature
                                ]
                            );

                        k->grad[col * width + feature] +=
                            static_cast<float>(
                                ds * q->data[
                                    row * width + feature
                                ]
                            );
                    }
                }
            }
        }
    };

    return Variable(node);
}

Variable Variable::cross_entropy(
    std::span<const std::uint32_t> targets
) const {
    if (data().dimensions() != 2) {
        throw std::invalid_argument(
            "Cross-entropy requires a logits matrix."
        );
    }

    const std::size_t rows = data().shape()[0];
    const std::size_t classes = data().shape()[1];

    if (targets.size() != rows) {
        throw std::invalid_argument(
            "One target is required per logits row."
        );
    }

    for (const auto target : targets) {
        if (target >= classes) {
            throw std::out_of_range(
                "Cross-entropy target outside vocabulary."
            );
        }
    }

    Tensor probabilities({rows, classes});

    double total_loss = 0.0;

    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t offset = row * classes;

        double maximum = data()[offset];

        for (std::size_t col = 0; col < classes; ++col) {
            const double x = data()[offset + col];

            if (!std::isfinite(x)) {
                throw std::runtime_error(
                    "Cross-entropy received non-finite logits."
                );
            }

            maximum = std::max(maximum, x);
        }

        double denominator = 0.0;

        for (std::size_t col = 0; col < classes; ++col) {
            denominator += std::exp(
                static_cast<double>(data()[offset + col]) -
                maximum
            );
        }

        const double log_denominator =
            std::log(denominator);

        total_loss +=
            log_denominator +
            (
                maximum -
                static_cast<double>(
                    data()[offset + targets[row]]
                )
            );

        for (std::size_t col = 0; col < classes; ++col) {
            probabilities[offset + col] =
                static_cast<float>(
                    std::exp(
                        static_cast<double>(
                            data()[offset + col]
                        ) - maximum
                    ) / denominator
                );
        }
    }

    const float loss = static_cast<float>(
        total_loss / static_cast<double>(rows)
    );

    if (!std::isfinite(loss)) {
        throw std::runtime_error(
            "Cross-entropy loss exceeded numeric range."
        );
    }

    auto node = std::make_shared<Node>();

    node->data = Tensor({1}, loss);
    node->grad = Tensor({1}, 0.0f);
    node->operation = Operation::CUSTOM;
    node->left = node_;

    auto parent = node_;

    node->custom_backward = [
        parent,
        probabilities = std::move(probabilities),
        labels = std::vector<std::uint32_t>(
            targets.begin(),
            targets.end()
        ),
        rows,
        classes
    ](const Tensor& gradient) {
        const float scale =
            gradient[0] / static_cast<float>(rows);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < classes; ++col) {
                const std::size_t i = row * classes + col;

                const float target =
                    col == labels[row] ? 1.0f : 0.0f;

                parent->grad[i] +=
                    scale * (probabilities[i] - target);
            }
        }
    };

    return Variable(node);
}

}