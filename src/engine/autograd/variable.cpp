#include "engine/autograd/variable.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace igris::engine {

Variable::Variable(const Tensor& data)
    : node_(std::make_shared<Node>()) {
    node_->data = data;
    node_->grad = Tensor(data.shape(), 0.0f);
}

Variable::Variable(std::shared_ptr<Node> node)
    : node_(std::move(node)) {
}

const Tensor& Variable::data() const {
    return node_->data;
}

const Tensor& Variable::grad() const {
    return node_->grad;
}

Variable operator+(
    const Variable& a,
    const Variable& b
) {
    auto node = std::make_shared<Variable::Node>();

    node->data = a.data() + b.data();
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Variable::Operation::ADD;
    node->left = a.node_;
    node->right = b.node_;

    return Variable(node);
}

Variable operator-(
    const Variable& a,
    const Variable& b
) {
    auto node = std::make_shared<Variable::Node>();

    node->data = a.data() - b.data();
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Variable::Operation::SUBTRACT;
    node->left = a.node_;
    node->right = b.node_;

    return Variable(node);
}

Variable operator*(
    const Variable& a,
    const Variable& b
) {
    auto node = std::make_shared<Variable::Node>();

    node->data = a.data() * b.data();
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Variable::Operation::MULTIPLY;
    node->left = a.node_;
    node->right = b.node_;

    return Variable(node);
}

Variable matmul(
    const Variable& a,
    const Variable& b
) {
    auto node = std::make_shared<Variable::Node>();

    node->data = a.data().matmul(b.data());
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Variable::Operation::MATMUL;
    node->left = a.node_;
    node->right = b.node_;

    return Variable(node);
}

Variable Variable::sum() const {
    auto node = std::make_shared<Node>();

    node->data = Tensor({1}, data().sum());
    node->grad = Tensor({1}, 0.0f);

    node->operation = Operation::SUM;
    node->left = node_;

    return Variable(node);
}

Variable Variable::relu() const {
    Tensor result(data().shape());

    for (std::size_t i = 0; i < data().size(); ++i) {
        result[i] = std::max(0.0f, data()[i]);
    }

    auto node = std::make_shared<Node>();

    node->data = std::move(result);
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Operation::RELU;
    node->left = node_;

    return Variable(node);
}

Variable Variable::sigmoid() const {
    Tensor result(data().shape());

    for (std::size_t i = 0; i < data().size(); ++i) {
        const float x = data()[i];

        if (x >= 0.0f) {
            const float z = std::exp(-x);
            result[i] = 1.0f / (1.0f + z);
        } else {
            const float z = std::exp(x);
            result[i] = z / (1.0f + z);
        }
    }

    auto node = std::make_shared<Node>();

    node->data = std::move(result);
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Operation::SIGMOID;
    node->left = node_;

    return Variable(node);
}

Variable Variable::softmax() const {
    const Tensor& input = data();

    if (input.dimensions() != 1 &&
        input.dimensions() != 2) {
        throw std::invalid_argument(
            "Softmax requires a 1D or 2D tensor."
        );
    }

    const std::size_t columns = input.shape().back();

    const std::size_t rows =
        input.dimensions() == 1 ? 1 : input.shape()[0];

    Tensor result(input.shape());

    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t offset = row * columns;

        float maximum = input[offset];

        for (std::size_t col = 1; col < columns; ++col) {
            maximum = std::max(
                maximum,
                input[offset + col]
            );
        }

        double denominator = 0.0;

        for (std::size_t col = 0; col < columns; ++col) {
            const std::size_t i = offset + col;

            result[i] = std::exp(input[i] - maximum);
            denominator += result[i];
        }

        for (std::size_t col = 0; col < columns; ++col) {
            const std::size_t i = offset + col;

            result[i] = static_cast<float>(
                result[i] / denominator
            );
        }
    }

    auto node = std::make_shared<Node>();

    node->data = std::move(result);
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Operation::SOFTMAX;
    node->left = node_;

    return Variable(node);
}

Variable Variable::gather_rows(
    std::span<const std::uint32_t> indices
) const {
    if (data().dimensions() != 2) {
        throw std::invalid_argument(
            "Row gathering requires a matrix."
        );
    }

    if (indices.empty()) {
        throw std::invalid_argument(
            "Row indices cannot be empty."
        );
    }

    const std::size_t rows = data().shape()[0];
    const std::size_t width = data().shape()[1];

    for (const auto index : indices) {
        if (index >= rows) {
            throw std::out_of_range(
                "Row index outside tensor."
            );
        }
    }

    Tensor result({indices.size(), width});

    for (std::size_t row = 0; row < indices.size(); ++row) {
        for (std::size_t col = 0; col < width; ++col) {
            result[row * width + col] =
                data()[indices[row] * width + col];
        }
    }

    auto node = std::make_shared<Node>();

    node->data = std::move(result);
    node->grad = Tensor(node->data.shape(), 0.0f);

    node->operation = Operation::GATHER_ROWS;
    node->left = node_;

    node->indices.assign(
        indices.begin(),
        indices.end()
    );

    return Variable(node);
}

void Variable::backward() {
    if (data().size() != 1) {
        throw std::invalid_argument(
            "Backward requires a scalar output."
        );
    }

    std::vector<std::shared_ptr<Node>> graph;
    std::unordered_set<Node*> visited;

    std::function<void(std::shared_ptr<Node>)> visit;

    visit = [&](std::shared_ptr<Node> current) {
        if (!current || visited.contains(current.get())) {
            return;
        }

        visited.insert(current.get());

        visit(current->left);
        visit(current->right);
        visit(current->third);

        graph.push_back(current);
    };

    visit(node_);

    for (auto& current : graph) {
        current->grad = Tensor(
            current->data.shape(),
            0.0f
        );
    }

    node_->grad[0] = 1.0f;

    for (auto it = graph.rbegin(); it != graph.rend(); ++it) {
        auto& current = *it;

        switch (current->operation) {
            case Operation::ADD:
                current->left->grad =
                    current->left->grad + current->grad;

                current->right->grad =
                    current->right->grad + current->grad;
                break;

            case Operation::SUBTRACT:
                current->left->grad =
                    current->left->grad + current->grad;

                current->right->grad =
                    current->right->grad +
                    current->grad * -1.0f;
                break;

            case Operation::MULTIPLY:
                current->left->grad =
                    current->left->grad +
                    current->grad * current->right->data;

                current->right->grad =
                    current->right->grad +
                    current->grad * current->left->data;
                break;

            case Operation::MATMUL:
                current->left->grad =
                    current->left->grad +
                    current->grad.matmul(
                        current->right->data.transpose()
                    );

                current->right->grad =
                    current->right->grad +
                    current->left->data.transpose().matmul(
                        current->grad
                    );
                break;

            case Operation::SUM:
                for (std::size_t i = 0;
                     i < current->left->grad.size();
                     ++i) {

                    current->left->grad[i] += current->grad[0];
                }
                break;

            case Operation::RELU:
                for (std::size_t i = 0;
                     i < current->data.size();
                     ++i) {

                    if (current->left->data[i] > 0.0f) {
                        current->left->grad[i] +=
                            current->grad[i];
                    }
                }
                break;

            case Operation::SIGMOID:
                for (std::size_t i = 0;
                     i < current->data.size();
                     ++i) {

                    const float y = current->data[i];

                    current->left->grad[i] +=
                        current->grad[i] * y * (1.0f - y);
                }
                break;

            case Operation::SOFTMAX: {
                const std::size_t columns =
                    current->data.shape().back();

                const std::size_t rows =
                    current->data.dimensions() == 1
                        ? 1
                        : current->data.shape()[0];

                for (std::size_t row = 0; row < rows; ++row) {
                    const std::size_t offset = row * columns;

                    double dot = 0.0;

                    for (std::size_t col = 0;
                         col < columns;
                         ++col) {

                        const std::size_t i = offset + col;

                        dot +=
                            static_cast<double>(current->grad[i]) *
                            current->data[i];
                    }

                    for (std::size_t col = 0;
                         col < columns;
                         ++col) {

                        const std::size_t i = offset + col;

                        current->left->grad[i] +=
                            static_cast<float>(
                                current->data[i] *
                                (current->grad[i] - dot)
                            );
                    }
                }
                break;
            }

            case Operation::GATHER_ROWS: {
                const std::size_t width =
                    current->left->data.shape()[1];

                for (std::size_t row = 0;
                     row < current->indices.size();
                     ++row) {

                    const std::size_t source =
                        current->indices[row];

                    for (std::size_t col = 0;
                         col < width;
                         ++col) {

                        current->left->grad[
                            source * width + col
                        ] += current->grad[
                            row * width + col
                        ];
                    }
                }
                break;
            }

            case Operation::CUSTOM:
                current->custom_backward(current->grad);
                break;

            case Operation::NONE:
                break;
        }
    }
}

void Variable::scale_grad(float factor) {
    if (!std::isfinite(factor) || factor < 0.0f) {
        throw std::invalid_argument(
            "Gradient scale must be finite and non-negative."
        );
    }

    if (node_->operation != Operation::NONE) {
        throw std::logic_error(
            "Gradient scaling requires a leaf variable."
        );
    }

    for (std::size_t i = 0; i < node_->grad.size(); ++i) {
        node_->grad[i] *= factor;
    }
}

void Variable::update(float learning_rate) {
    if (!std::isfinite(learning_rate) ||
        learning_rate <= 0.0f) {
        throw std::invalid_argument(
            "Learning rate must be finite and positive."
        );
    }

    for (std::size_t i = 0; i < node_->data.size(); ++i) {
        node_->data[i] -=
            learning_rate * node_->grad[i];
    }
}

}