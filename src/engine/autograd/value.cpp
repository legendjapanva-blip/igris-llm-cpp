
#include "engine/autograd/value.hpp"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <unordered_set>
#include <vector>


namespace igris::engine {

Value::Value(float value)
    : node_(std::make_shared<Node>()) {
    node_->data = value;
}

Value::Value(std::shared_ptr<Node> node)
    : node_(std::move(node)) {
}

float Value::data() const {
    return node_->data;
}

float Value::grad() const {
    return node_->grad;
}


// Addition

Value operator+(const Value& a, const Value& b) {
    auto node = std::make_shared<Value::Node>();

    node->data = a.data() + b.data();
    node->operation = Value::Operation::ADD;
    node->left = a.node_;
    node->right = b.node_;

    return Value(node);
}


// Subtraction

Value operator-(const Value& a, const Value& b) {
    auto node = std::make_shared<Value::Node>();

    node->data = a.data() - b.data();
    node->operation = Value::Operation::SUBTRACT;
    node->left = a.node_;
    node->right = b.node_;

    return Value(node);
}


// Multiplication

Value operator*(const Value& a, const Value& b) {
    auto node = std::make_shared<Value::Node>();

    node->data = a.data() * b.data();
    node->operation = Value::Operation::MULTIPLY;
    node->left = a.node_;
    node->right = b.node_;

    return Value(node);
}


// Division

Value operator/(const Value& a, const Value& b) {
    if (b.data() == 0.0f) {
        throw std::domain_error("Division by zero.");
    }

    auto node = std::make_shared<Value::Node>();

    node->data = a.data() / b.data();
    node->operation = Value::Operation::DIVIDE;
    node->left = a.node_;
    node->right = b.node_;

    return Value(node);
}


// Scalar operations

Value operator+(const Value& a, float scalar) {
    return a + Value(scalar);
}

Value operator-(const Value& a, float scalar) {
    return a - Value(scalar);
}

Value operator*(const Value& a, float scalar) {
    return a * Value(scalar);
}

Value operator/(const Value& a, float scalar) {
    return a / Value(scalar);
}


// Power

Value Value::pow(float exponent) const {
    if (data() < 0.0f && std::floor(exponent) != exponent) {
        throw std::domain_error(
            "Fractional power of a negative value is unsupported."
        );
    }

    if (data() == 0.0f && exponent < 0.0f) {
        throw std::domain_error(
            "Negative power of zero is undefined."
        );
    }

    auto node = std::make_shared<Node>();

    node->data = std::pow(data(), exponent);
    node->operation = Operation::POWER;
    node->left = node_;
    node->exponent = exponent;

    return Value(node);
}


// ReLU

Value Value::relu() const {
    auto node = std::make_shared<Node>();

    node->data = data() > 0.0f ? data() : 0.0f;
    node->operation = Operation::RELU;
    node->left = node_;

    return Value(node);
}


// Backpropagation

void Value::backward() {

    std::vector<std::shared_ptr<Node>> graph;
    std::unordered_set<Node*> visited;

    std::function<void(std::shared_ptr<Node>)> build_graph;

    build_graph = [&](std::shared_ptr<Node> current) {
        if (!current || visited.contains(current.get())) {
            return;
        }

        visited.insert(current.get());

        build_graph(current->left);
        build_graph(current->right);

        graph.push_back(current);
    };

    build_graph(node_);

    for (auto& current : graph) {
        current->grad = 0.0f;
    }

    node_->grad = 1.0f;

    for (auto it = graph.rbegin(); it != graph.rend(); ++it) {

        auto& current = *it;

        switch (current->operation) {

            case Operation::ADD:
                current->left->grad += current->grad;
                current->right->grad += current->grad;
                break;

            case Operation::SUBTRACT:
                current->left->grad += current->grad;
                current->right->grad -= current->grad;
                break;

            case Operation::MULTIPLY:
                current->left->grad +=
                    current->right->data * current->grad;

                current->right->grad +=
                    current->left->data * current->grad;
                break;

            case Operation::DIVIDE:
                current->left->grad +=
                    current->grad / current->right->data;

                current->right->grad -=
                    current->grad * current->left->data /
                    (current->right->data * current->right->data);
                break;

            case Operation::POWER:
                current->left->grad +=
                    current->exponent *
                    std::pow(
                        current->left->data,
                        current->exponent - 1.0f
                    ) * current->grad;
                break;

            case Operation::RELU:
                if (current->left->data > 0.0f) {
                    current->left->grad += current->grad;
                }
                break;

            case Operation::NONE:
                break;
        }
    }
}

}
