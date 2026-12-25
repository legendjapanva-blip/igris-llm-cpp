#include "engine/cuda/cuda_attention.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    using igris::cuda_backend::DeviceTensor;
    using igris::cuda_backend::causal_attention_backward;
    using igris::cuda_backend::causal_attention_forward;

    void expect_values(
        const std::vector<float>& actual,
        const std::vector<double>& expected,
        double tolerance = 2e-5
    )
    {
        if (actual.size() != expected.size())
        {
            throw std::runtime_error(
                "Attention result size mismatch"
            );
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (!std::isfinite(actual[i]) ||
                !std::isfinite(expected[i]) ||
                std::abs(actual[i] - expected[i]) >
                    tolerance
            )
            {
                throw std::runtime_error(
                    "Attention numerical comparison failed"
                );
            }
        }
    }

    std::vector<double> cpu_attention(
        const std::vector<float>& query,
        const std::vector<float>& key,
        const std::vector<float>& value,
        std::size_t tokens,
        std::size_t width,
        std::size_t heads
    )
    {
        const std::size_t head_width = width / heads;

        const double scale =
            1.0 / std::sqrt(
                static_cast<double>(head_width)
            );

        std::vector<double> output(tokens * width, 0.0);

        for (
            std::size_t t = 0;
            t < tokens;
            ++t
        )
        {
            for (
                std::size_t head = 0;
                head < heads;
                ++head
            )
            {
                std::vector<double> scores(t + 1);
                double maximum = -1e300;

                for (
                    std::size_t j = 0;
                    j <= t;
                    ++j
                )
                {
                    double dot = 0.0;

                    for (
                        std::size_t d = 0;
                        d < head_width;
                        ++d
                    )
                    {
                        const std::size_t q_index =
                            t * width +
                            head * head_width + d;

                        const std::size_t k_index =
                            j * width +
                            head * head_width + d;

                        dot +=
                            query[q_index] *
                            key[k_index];
                    }

                    scores[j] = dot * scale;
                    maximum =
                        std::max(maximum, scores[j]);
                }

                double denominator = 0.0;

                for (double& score : scores)
                {
                    score = std::exp(score - maximum);
                    denominator += score;
                }

                for (
                    std::size_t d = 0;
                    d < head_width;
                    ++d
                )
                {
                    double sum = 0.0;

                    for (
                        std::size_t j = 0;
                        j <= t;
                        ++j
                    )
                    {
                        const std::size_t v_index =
                            j * width +
                            head * head_width + d;

                        sum +=
                            (scores[j] / denominator) *
                            value[v_index];
                    }

                    output[
                        t * width +
                        head * head_width + d
                    ] = sum;
                }
            }
        }

        return output;
    }

    double objective(
        const std::vector<float>& query,
        const std::vector<float>& key,
        const std::vector<float>& value,
        const std::vector<float>& seed,
        std::size_t tokens,
        std::size_t width,
        std::size_t heads
    )
    {
        const auto output = cpu_attention(
            query,
            key,
            value,
            tokens,
            width,
            heads
        );

        double result = 0.0;

        for (std::size_t i = 0; i < output.size(); ++i)
        {
            result += output[i] * seed[i];
        }

        return result;
    }

    void test_forward()
    {
        const std::vector<float> query = {
            0.2f, -0.3f, 0.4f, 0.1f,
            0.5f, 0.2f, -0.1f, 0.7f,
            -0.4f, 0.6f, 0.3f, -0.2f
        };

        const std::vector<float> key = {
            0.1f, 0.5f, -0.2f, 0.3f,
            -0.4f, 0.8f, 0.6f, 0.1f,
            0.7f, -0.3f, 0.2f, 0.5f
        };

        const std::vector<float> value = {
            1.0f, 2.0f, -1.0f, 0.5f,
            3.0f, -2.0f, 0.5f, 1.5f,
            -1.0f, 4.0f, 2.0f, -0.5f
        };

        constexpr std::size_t tokens = 3;
        constexpr std::size_t width = 4;
        constexpr std::size_t heads = 2;

        auto q = DeviceTensor::from_host(
            query, tokens, width
        );

        auto k = DeviceTensor::from_host(
            key, tokens, width
        );

        auto v = DeviceTensor::from_host(
            value, tokens, width
        );

        auto output = causal_attention_forward(
            q, k, v, heads
        );

        expect_values(
            output.to_host(),
            cpu_attention(
                query,
                key,
                value,
                tokens,
                width,
                heads
            )
        );
    }

    void test_causal_mask()
    {
        const std::vector<float> query(6, 0.0f);
        const std::vector<float> key(6, 0.0f);

        std::vector<float> value_a = {
            1.0f, 2.0f,
            3.0f, 4.0f,
            5.0f, 6.0f
        };

        std::vector<float> value_b = value_a;

        value_b[4] = 105.0f;
        value_b[5] = 206.0f;

        auto q = DeviceTensor::from_host(query, 3, 2);
        auto k = DeviceTensor::from_host(key, 3, 2);

        auto va = DeviceTensor::from_host(value_a, 3, 2);
        auto vb = DeviceTensor::from_host(value_b, 3, 2);

        const auto output_a =
            causal_attention_forward(q, k, va, 1).to_host();

        const auto output_b =
            causal_attention_forward(q, k, vb, 1).to_host();

        // Position zero can only attend to position zero.
        if (std::abs(output_a[0] - output_b[0]) > 1e-6f ||
            std::abs(output_a[1] - output_b[1]) > 1e-6f)
        {
            throw std::runtime_error(
                "Causal mask allowed future information"
            );
        }

        if (std::abs(output_a[4] - output_b[4]) < 1.0f)
        {
            throw std::runtime_error(
                "Later position failed to use its value"
            );
        }
    }

    void test_gradients_against_finite_difference()
    {
        constexpr std::size_t tokens = 3;
        constexpr std::size_t width = 4;
        constexpr std::size_t heads = 2;

        std::vector<float> query = {
            0.2f, -0.3f, 0.4f, 0.1f,
            0.5f, 0.2f, -0.1f, 0.7f,
            -0.4f, 0.6f, 0.3f, -0.2f
        };

        std::vector<float> key = {
            0.1f, 0.5f, -0.2f, 0.3f,
            -0.4f, 0.8f, 0.6f, 0.1f,
            0.7f, -0.3f, 0.2f, 0.5f
        };

        std::vector<float> value = {
            1.0f, 2.0f, -1.0f, 0.5f,
            3.0f, -2.0f, 0.5f, 1.5f,
            -1.0f, 4.0f, 2.0f, -0.5f
        };

        const std::vector<float> seed = {
            0.7f, -0.3f, 0.2f, 1.1f,
            -0.6f, 0.4f, 0.8f, -0.2f,
            0.3f, 0.9f, -0.5f, 0.6f
        };

        auto q = DeviceTensor::from_host(query, tokens, width);
        auto k = DeviceTensor::from_host(key, tokens, width);
        auto v = DeviceTensor::from_host(value, tokens, width);
        auto upstream = DeviceTensor::from_host(seed, tokens, width);

        auto gradients = causal_attention_backward(
            q, k, v, upstream, heads
        );

        const std::vector<std::vector<float>> actual = {
            gradients.query.to_host(),
            gradients.key.to_host(),
            gradients.value.to_host()
        };

        std::vector<std::vector<float>*> inputs = {
            &query,
            &key,
            &value
        };

        constexpr float step = 0.001f;
        constexpr double tolerance = 0.0015;

        for (std::size_t tensor = 0; tensor < 3; ++tensor)
        {
            for (
                std::size_t i = 0;
                i < inputs[tensor]->size();
                ++i
            )
            {
                const float original =
                    (*inputs[tensor])[i];

                (*inputs[tensor])[i] = original + step;

                const double plus = objective(
                    query, key, value, seed,
                    tokens, width, heads
                );

                const float upper =
                    (*inputs[tensor])[i];

                (*inputs[tensor])[i] = original - step;

                const double minus = objective(
                    query, key, value, seed,
                    tokens, width, heads
                );

                const float lower =
                    (*inputs[tensor])[i];

                (*inputs[tensor])[i] = original;

                const double numerical =
                    (plus - minus) /
                    (static_cast<double>(upper) - lower);

                if (!std::isfinite(actual[tensor][i]) ||
                    std::abs(
                        actual[tensor][i] - numerical
                    ) > tolerance)
                {
                    throw std::runtime_error(
                        "Attention finite-difference gradient failed"
                    );
                }
            }
        }
    }

    void test_invalid_head_count()
    {
        auto q = DeviceTensor::from_host(
            {1.0f, 2.0f, 3.0f},
            1, 3
        );

        bool rejected = false;

        try
        {
            auto output = causal_attention_forward(
                q, q, q, 2
            );
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Invalid head count was accepted"
            );
        }
    }

    void test_empty_sequence()
    {
        DeviceTensor q(0, 4);
        DeviceTensor k(0, 4);
        DeviceTensor v(0, 4);

        auto output = causal_attention_forward(
            q, k, v, 2
        );

        if (!output.to_host().empty())
        {
            throw std::runtime_error(
                "Empty attention output is incorrect"
            );
        }

        auto gradients = causal_attention_backward(
            q,
            k,
            v,
            DeviceTensor(0, 4),
            2
        );

        if (!gradients.query.to_host().empty() ||
            !gradients.key.to_host().empty() ||
            !gradients.value.to_host().empty())
        {
            throw std::runtime_error(
                "Empty attention gradients are incorrect"
            );
        }
    }
}

int main()
{
    try
    {
        test_forward();
        test_causal_mask();
        test_gradients_against_finite_difference();
        test_invalid_head_count();
        test_empty_sequence();

        std::cout
            << "CUDA causal attention tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA attention test error: "
            << error.what() << '\n';

        return 1;
    }
}