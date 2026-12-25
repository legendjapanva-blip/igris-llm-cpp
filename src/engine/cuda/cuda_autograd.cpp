#include "engine/cuda/cuda_autograd.hpp"

#include "engine/cuda/cuda_attention.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace igris::cuda_backend
{
    struct CudaVariable::Node
    {
        enum class Operation
        {
            Leaf,
            Add,
            Matmul,
            Relu,
            LayerNorm,
            CausalAttention
        };

        DeviceTensor value;
        std::unique_ptr<DeviceTensor> gradient;

        bool requires_grad;
        Operation operation;

        float epsilon = 0.00001f;
        std::size_t heads = 0;

        std::vector<std::shared_ptr<Node>> parents;

        Node(
            DeviceTensor tensor,
            bool needs_grad,
            Operation op
        )
            : value(std::move(tensor)),
              requires_grad(needs_grad),
              operation(op)
        {
            if (value.device_index() < 0)
            {
                throw std::invalid_argument(
                    "Cannot use a moved-from tensor"
                );
            }
        }
    };

    CudaVariable::CudaVariable(
        DeviceTensor value,
        bool requires_grad
    )
        : node_(std::make_shared<Node>(
            std::move(value),
            requires_grad,
            Node::Operation::Leaf
        ))
    {
    }

    CudaVariable::CudaVariable(
        std::shared_ptr<Node> node
    )
        : node_(std::move(node))
    {
    }

    const DeviceTensor& CudaVariable::value() const noexcept
    {
        return node_->value;
    }

    const DeviceTensor* CudaVariable::grad() const noexcept
    {
        return node_->gradient.get();
    }

    bool CudaVariable::requires_grad() const noexcept
    {
        return node_->requires_grad;
    }

    CudaVariable add(
        const CudaVariable& a,
        const CudaVariable& b
    )
    {
        DeviceTensor result = add(
            a.node_->value,
            b.node_->value
        );

        const bool needs_grad =
            a.node_->requires_grad ||
            b.node_->requires_grad;

        auto node = std::make_shared<CudaVariable::Node>(
            std::move(result),
            needs_grad,
            CudaVariable::Node::Operation::Add
        );

        if (needs_grad)
        {
            node->parents = {a.node_, b.node_};
        }

        return CudaVariable(std::move(node));
    }

    CudaVariable matmul(
        const CudaVariable& a,
        const CudaVariable& b
    )
    {
        DeviceTensor result = matmul(
            a.node_->value,
            b.node_->value
        );

        const bool needs_grad =
            a.node_->requires_grad ||
            b.node_->requires_grad;

        auto node = std::make_shared<CudaVariable::Node>(
            std::move(result),
            needs_grad,
            CudaVariable::Node::Operation::Matmul
        );

        if (needs_grad)
        {
            node->parents = {a.node_, b.node_};
        }

        return CudaVariable(std::move(node));
    }

    CudaVariable causal_attention(
        const CudaVariable& query,
        const CudaVariable& key,
        const CudaVariable& value,
        std::size_t heads
    )
    {
        DeviceTensor result =
            causal_attention_forward(
                query.node_->value,
                key.node_->value,
                value.node_->value,
                heads
            );

        const bool needs_grad =
            query.node_->requires_grad ||
            key.node_->requires_grad ||
            value.node_->requires_grad;

        auto node = std::make_shared<CudaVariable::Node>(
            std::move(result),
            needs_grad,
            CudaVariable::Node::Operation::CausalAttention
        );

        node->heads = heads;

        if (needs_grad)
        {
            node->parents = {
                query.node_,
                key.node_,
                value.node_
            };
        }

        return CudaVariable(std::move(node));
    }

    CudaVariable CudaVariable::relu() const
    {
        DeviceTensor result =
            igris::cuda_backend::relu(node_->value);

        auto node = std::make_shared<Node>(
            std::move(result),
            node_->requires_grad,
            Node::Operation::Relu
        );

        if (node->requires_grad)
        {
            node->parents = {node_};
        }

        return CudaVariable(std::move(node));
    }

    CudaVariable CudaVariable::layer_norm(
        float epsilon
    ) const
    {
        DeviceTensor result =
            igris::cuda_backend::layer_norm(
                node_->value,
                epsilon
            );

        auto node = std::make_shared<Node>(
            std::move(result),
            node_->requires_grad,
            Node::Operation::LayerNorm
        );

        node->epsilon = epsilon;

        if (node->requires_grad)
        {
            node->parents = {node_};
        }

        return CudaVariable(std::move(node));
    }

    void CudaVariable::backward()
    {
        if (!node_->requires_grad)
        {
            throw std::logic_error(
                "Output does not require gradients"
            );
        }

        if (node_->value.rows() != 1 ||
            node_->value.cols() != 1)
        {
            throw std::invalid_argument(
                "Implicit backward requires a 1x1 output"
            );
        }

        backward(
            DeviceTensor::from_host({1.0f}, 1, 1)
        );
    }

    void CudaVariable::backward(DeviceTensor seed)
    {
        if (!node_->requires_grad)
        {
            throw std::logic_error(
                "Output does not require gradients"
            );
        }

        if (seed.rows() != node_->value.rows() ||
            seed.cols() != node_->value.cols())
        {
            throw std::invalid_argument(
                "Gradient seed shape mismatch"
            );
        }

        if (seed.device_index() != node_->value.device_index())
        {
            throw std::invalid_argument(
                "Gradient seed device mismatch"
            );
        }

        using NodePtr = std::shared_ptr<Node>;

        std::vector<NodePtr> order;
        std::unordered_set<Node*> visited;
        std::vector<std::pair<NodePtr, bool>> stack;

        stack.emplace_back(node_, false);

        while (!stack.empty())
        {
            auto entry = std::move(stack.back());
            stack.pop_back();

            NodePtr current = std::move(entry.first);

            if (entry.second)
            {
                order.push_back(current);
                continue;
            }

            if (!visited.insert(current.get()).second)
            {
                continue;
            }

            stack.emplace_back(current, true);

            for (const auto& parent : current->parents)
            {
                if (parent->requires_grad)
                {
                    stack.emplace_back(parent, false);
                }
            }
        }

        for (const auto& current : order)
        {
            current->gradient.reset();
        }

        node_->gradient =
            std::make_unique<DeviceTensor>(std::move(seed));

        auto accumulate = [](
            const NodePtr& target,
            DeviceTensor contribution
        )
        {
            if (!target->requires_grad)
            {
                return;
            }

            if (!target->gradient)
            {
                target->gradient =
                    std::make_unique<DeviceTensor>(
                        std::move(contribution)
                    );
            }
            else
            {
                DeviceTensor combined = add(
                    *target->gradient,
                    contribution
                );

                target->gradient =
                    std::make_unique<DeviceTensor>(
                        std::move(combined)
                    );
            }
        };

        for (auto it = order.rbegin(); it != order.rend(); ++it)
        {
            const NodePtr& current = *it;

            if (!current->gradient)
            {
                continue;
            }

            const DeviceTensor& gradient =
                *current->gradient;

            if (current->operation == Node::Operation::Leaf)
            {
                continue;
            }

            if (current->operation == Node::Operation::Relu)
            {
                const NodePtr& parent = current->parents.at(0);

                accumulate(
                    parent,
                    relu_backward(parent->value, gradient)
                );

                continue;
            }

            if (current->operation == Node::Operation::LayerNorm)
            {
                const NodePtr& parent = current->parents.at(0);

                accumulate(
                    parent,
                    layer_norm_backward(
                        parent->value,
                        gradient,
                        current->epsilon
                    )
                );

                continue;
            }

            if (current->operation ==
                Node::Operation::CausalAttention)
            {
                const NodePtr& query = current->parents.at(0);
                const NodePtr& key = current->parents.at(1);
                const NodePtr& value = current->parents.at(2);

                CausalAttentionGradients attention_gradients =
                    causal_attention_backward(
                        query->value,
                        key->value,
                        value->value,
                        gradient,
                        current->heads
                    );

                accumulate(
                    query,
                    std::move(attention_gradients.query)
                );

                accumulate(
                    key,
                    std::move(attention_gradients.key)
                );

                accumulate(
                    value,
                    std::move(attention_gradients.value)
                );

                continue;
            }

            const NodePtr& a = current->parents.at(0);
            const NodePtr& b = current->parents.at(1);

            if (current->operation == Node::Operation::Add)
            {
                if (a->requires_grad)
                {
                    accumulate(a, gradient.clone());
                }

                if (b->requires_grad)
                {
                    accumulate(b, gradient.clone());
                }
            }
            else if (current->operation == Node::Operation::Matmul)
            {
                if (a->requires_grad)
                {
                    DeviceTensor bt = transpose(b->value);

                    accumulate(
                        a,
                        matmul(gradient, bt)
                    );
                }

                if (b->requires_grad)
                {
                    DeviceTensor at = transpose(a->value);

                    accumulate(
                        b,
                        matmul(at, gradient)
                    );
                }
            }
        }
    }

    void CudaVariable::sgd_step(float learning_rate)
    {
        if (!std::isfinite(learning_rate) ||
            learning_rate <= 0.0f)
        {
            throw std::invalid_argument(
                "Learning rate must be finite and positive"
            );
        }

        if (!node_->requires_grad)
        {
            throw std::logic_error(
                "Cannot update a constant variable"
            );
        }

        if (node_->operation != Node::Operation::Leaf)
        {
            throw std::logic_error(
                "SGD can update only leaf parameters"
            );
        }

        if (!node_->gradient)
        {
            throw std::logic_error(
                "Parameter has no gradient. Run backward first."
            );
        }

        DeviceTensor delta =
            node_->gradient->scaled(-learning_rate);

        node_->value = add(node_->value, delta);
        node_->gradient.reset();
    }
}