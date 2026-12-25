#include "engine/cuda/cuda_attention.hpp"
#include "engine/cuda/cuda_autograd.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    using igris::cuda_backend::CudaVariable;
    using igris::cuda_backend::DeviceTensor;
    using igris::cuda_backend::causal_attention;
    using igris::cuda_backend::causal_attention_backward;

    void compare(
        const std::vector<float>& actual,
        const std::vector<float>& expected,
        float tolerance = 1e-5f
    )
    {
        if (actual.size() != expected.size())
        {
            throw std::runtime_error("Vector size mismatch");
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) > tolerance)
            {
                throw std::runtime_error(
                    "Autograd attention comparison failed"
                );
            }
        }
    }

    void test_attention_graph_gradients()
    {
        constexpr std::size_t tokens = 3;
        constexpr std::size_t width = 4;
        constexpr std::size_t heads = 2;

        const std::vector<float> q_values = {
            0.2f, -0.3f, 0.4f, 0.1f,
            0.5f, 0.2f, -0.1f, 0.7f,
            -0.4f, 0.6f, 0.3f, -0.2f
        };

        const std::vector<float> k_values = {
            0.1f, 0.5f, -0.2f, 0.3f,
            -0.4f, 0.8f, 0.6f, 0.1f,
            0.7f, -0.3f, 0.2f, 0.5f
        };

        const std::vector<float> v_values = {
            1.0f, 2.0f, -1.0f, 0.5f,
            3.0f, -2.0f, 0.5f, 1.5f,
            -1.0f, 4.0f, 2.0f, -0.5f
        };

        const std::vector<float> seed_values = {
            0.7f, -0.3f, 0.2f, 1.1f,
            -0.6f, 0.4f, 0.8f, -0.2f,
            0.3f, 0.9f, -0.5f, 0.6f
        };

        CudaVariable query(
            DeviceTensor::from_host(q_values, tokens, width)
        );

        CudaVariable key(
            DeviceTensor::from_host(k_values, tokens, width)
        );

        CudaVariable value(
            DeviceTensor::from_host(v_values, tokens, width)
        );

        auto output = causal_attention(
            query,
            key,
            value,
            heads
        );

        DeviceTensor seed =
            DeviceTensor::from_host(
                seed_values,
                tokens,
                width
            );

        const auto expected =
            causal_attention_backward(
                query.value(),
                key.value(),
                value.value(),
                seed,
                heads
            );

        output.backward(std::move(seed));

        if (!query.grad() || !key.grad() || !value.grad())
        {
            throw std::runtime_error(
                "Attention graph did not provide all gradients"
            );
        }

        compare(
            query.grad()->to_host(),
            expected.query.to_host()
        );

        compare(
            key.grad()->to_host(),
            expected.key.to_host()
        );

        compare(
            value.grad()->to_host(),
            expected.value.to_host()
        );
    }

    void test_shared_query_and_key()
    {
        constexpr std::size_t tokens = 2;
        constexpr std::size_t width = 2;
        constexpr std::size_t heads = 1;

        CudaVariable shared(
            DeviceTensor::from_host(
                {
                    0.2f, 0.5f,
                    -0.3f, 0.7f
                },
                tokens,
                width
            )
        );

        CudaVariable value(
            DeviceTensor::from_host(
                {
                    1.0f, 2.0f,
                    3.0f, 4.0f
                },
                tokens,
                width
            )
        );

        auto output = causal_attention(
            shared,
            shared,
            value,
            heads
        );

        DeviceTensor seed =
            DeviceTensor::from_host(
                {
                    0.5f, -0.2f,
                    1.0f, 0.3f
                },
                tokens,
                width
            );

        const auto direct =
            causal_attention_backward(
                shared.value(),
                shared.value(),
                value.value(),
                seed,
                heads
            );

        auto expected_shared =
            igris::cuda_backend::add(
                direct.query,
                direct.key
            );

        output.backward(std::move(seed));

        if (!shared.grad())
        {
            throw std::runtime_error(
                "Shared Q/K tensor did not receive a gradient"
            );
        }

        compare(
            shared.grad()->to_host(),
            expected_shared.to_host()
        );

        if (!value.grad())
        {
            throw std::runtime_error(
                "Value tensor gradient is missing"
            );
        }

        compare(
            value.grad()->to_host(),
            direct.value.to_host()
        );
    }
}

int main()
{
    try
    {
        test_attention_graph_gradients();
        test_shared_query_and_key();

        std::cout
            << "CUDA attention autograd tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA attention autograd test error: "
            << error.what() << '\n';

        return 1;
    }
}