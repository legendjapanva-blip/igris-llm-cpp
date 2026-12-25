#include "model/layers/cuda_linear.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    using igris::cuda_backend::CudaLinear;
    using igris::cuda_backend::CudaVariable;
    using igris::cuda_backend::DeviceTensor;

    void expect_values(
        const std::vector<float>& actual,
        const std::vector<float>& expected,
        float tolerance = 1e-5f
    )
    {
        if (actual.size() != expected.size())
        {
            throw std::runtime_error(
                "Vector size mismatch"
            );
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (!std::isfinite(actual[i]) ||
                !std::isfinite(expected[i]) ||
                std::abs(actual[i] - expected[i]) >
                    tolerance)
            {
                throw std::runtime_error(
                    "Numerical comparison failed"
                );
            }
        }
    }

    CudaVariable make_input(
        const std::vector<float>& values,
        std::size_t rows,
        std::size_t cols,
        bool requires_grad = true
    )
    {
        return CudaVariable(
            DeviceTensor::from_host(
                values,
                rows,
                cols
            ),
            requires_grad
        );
    }

    void test_initialization()
    {
        CudaLinear layer(3, 2, 42);

        if (layer.weights().value().rows() != 3 ||
            layer.weights().value().cols() != 2)
        {
            throw std::runtime_error(
                "Weight shape incorrect"
            );
        }

        if (layer.bias().value().rows() != 1 ||
            layer.bias().value().cols() != 2)
        {
            throw std::runtime_error(
                "Bias shape incorrect"
            );
        }

        expect_values(
            layer.bias().value().to_host(),
            {0.0f, 0.0f}
        );

        CudaLinear same_seed(3, 2, 42);

        expect_values(
            layer.weights().value().to_host(),
            same_seed.weights().value().to_host()
        );
    }

    void test_forward()
    {
        CudaLinear layer(2, 2, 42);

        auto input = make_input(
            {2.0f, -1.0f},
            1, 2
        );

        const auto weights =
            layer.weights().value().to_host();

        const auto bias =
            layer.bias().value().to_host();

        std::vector<float> expected(2);

        for (std::size_t col = 0; col < 2; ++col)
        {
            expected[col] =
                2.0f * weights[col] -
                weights[2 + col] +
                bias[col];
        }

        auto output = layer.forward(input);

        expect_values(
            output.value().to_host(),
            expected
        );
    }

    void test_backward()
    {
        CudaLinear layer(2, 2, 42);

        auto input = make_input(
            {2.0f, -1.0f},
            1, 2
        );

        auto output = layer.forward(input);

        output.backward(
            DeviceTensor::from_host(
                {3.0f, 4.0f},
                1, 2
            )
        );

        if (!layer.weights().grad() ||
            !layer.bias().grad() ||
            !input.grad())
        {
            throw std::runtime_error(
                "Expected gradients are missing"
            );
        }

        expect_values(
            layer.weights().grad()->to_host(),
            {
                6.0f, 8.0f,
                -3.0f, -4.0f
            }
        );

        expect_values(
            layer.bias().grad()->to_host(),
            {3.0f, 4.0f}
        );
    }

    void test_sgd_update()
    {
        CudaLinear layer(2, 2, 42);

        const auto old_weights =
            layer.weights().value().to_host();

        const auto old_bias =
            layer.bias().value().to_host();

        {
            auto input = make_input(
                {2.0f, -1.0f},
                1, 2
            );

            auto output = layer.forward(input);

            output.backward(
                DeviceTensor::from_host(
                    {3.0f, 4.0f},
                    1, 2
                )
            );
        }

        constexpr float learning_rate = 0.1f;

        layer.sgd_step(learning_rate);

        const std::vector<float> weight_grad = {
            6.0f, 8.0f,
            -3.0f, -4.0f
        };

        const std::vector<float> bias_grad = {
            3.0f, 4.0f
        };

        std::vector<float> expected_weights =
            old_weights;

        std::vector<float> expected_bias =
            old_bias;

        for (
            std::size_t i = 0;
            i < expected_weights.size();
            ++i
        )
        {
            expected_weights[i] -=
                learning_rate * weight_grad[i];
        }

        for (
            std::size_t i = 0;
            i < expected_bias.size();
            ++i
        )
        {
            expected_bias[i] -=
                learning_rate * bias_grad[i];
        }

        expect_values(
            layer.weights().value().to_host(),
            expected_weights
        );

        expect_values(
            layer.bias().value().to_host(),
            expected_bias
        );

        if (layer.weights().grad() ||
            layer.bias().grad())
        {
            throw std::runtime_error(
                "SGD should clear updated gradients"
            );
        }
    }

    float squared_output_loss(CudaLinear& layer)
    {
        auto input = make_input(
            {1.0f},
            1, 1,
            false
        );

        auto output = layer.forward(input);

        const float value =
            output.value().to_host().at(0);

        return value * value;
    }

    void test_learning()
    {
        CudaLinear layer(1, 1, 42);

        const float initial_loss =
            squared_output_loss(layer);

        constexpr float learning_rate = 0.05f;
        constexpr int steps = 30;

        for (int step = 0; step < steps; ++step)
        {
            {
                auto input = make_input(
                    {1.0f},
                    1, 1,
                    false
                );

                auto output = layer.forward(input);

                // For loss = y^2, dLoss/dy = 2*y.

                auto output_value =
                    output.value().to_host();

                auto seed =
                    DeviceTensor::from_host(
                        {2.0f * output_value.at(0)},
                        1, 1
                    );

                output.backward(std::move(seed));
            }

            layer.sgd_step(learning_rate);
        }

        const float final_loss =
            squared_output_loss(layer);

        if (!std::isfinite(final_loss) ||
            final_loss >= initial_loss)
        {
            throw std::runtime_error(
                "Training did not reduce loss"
            );
        }

        std::cout
            << "Initial loss: " << initial_loss << '\n'
            << "Final loss: " << final_loss << '\n';
    }

    void test_invalid_input()
    {
        CudaLinear layer(2, 3);

        auto input = make_input(
            {1.0f, 2.0f, 3.0f},
            1, 3
        );

        bool rejected = false;

        try
        {
            auto output = layer.forward(input);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Invalid input shape was accepted"
            );
        }
    }

    void test_invalid_learning_rate()
    {
        CudaLinear layer(1, 1);

        bool rejected = false;

        try
        {
            layer.sgd_step(-0.1f);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Invalid learning rate was accepted"
            );
        }
    }
}

int main()
{
    try
    {
        test_initialization();
        test_forward();
        test_backward();
        test_sgd_update();
        test_learning();
        test_invalid_input();
        test_invalid_learning_rate();

        std::cout
            << "CUDA Linear layer tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA Linear test error: "
            << error.what() << '\n';

        return 1;
    }
}