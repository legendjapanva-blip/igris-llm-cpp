#pragma once

#include "engine/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace igris::engine {

class Variable {
public:
    explicit Variable(const Tensor& data);

    const Tensor& data() const;
    const Tensor& grad() const;

    Variable relu() const;
    Variable sigmoid() const;
    Variable softmax() const;
    Variable sum() const;

    Variable gather_rows(
        std::span<const std::uint32_t> indices
    ) const;

    Variable layer_norm(float epsilon = 0.00001f) const;

    Variable cross_entropy(
        std::span<const std::uint32_t> targets
    ) const;

    static Variable causal_attention(
        const Variable& query,
        const Variable& key,
        const Variable& value,
        std::size_t heads
    );

    void backward();

    void update(float learning_rate);

    void scale_grad(float factor);

    friend Variable operator+(
        const Variable& a,
        const Variable& b
    );

    friend Variable operator-(
        const Variable& a,
        const Variable& b
    );

    friend Variable operator*(
        const Variable& a,
        const Variable& b
    );

    friend Variable matmul(
        const Variable& a,
        const Variable& b
    );

private:
    enum class Operation {
        NONE,
        ADD,
        SUBTRACT,
        MULTIPLY,
        MATMUL,
        SUM,
        RELU,
        SIGMOID,
        SOFTMAX,
        GATHER_ROWS,
        CUSTOM
    };

    struct Node {
        Tensor data;
        Tensor grad;

        Operation operation = Operation::NONE;

        std::shared_ptr<Node> left;
        std::shared_ptr<Node> right;
        std::shared_ptr<Node> third;

        std::vector<std::uint32_t> indices;

        std::function<void(const Tensor&)> custom_backward;
    };

    std::shared_ptr<Node> node_;

    explicit Variable(std::shared_ptr<Node> node);
};

}