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

    void test_relu()
    {
        CudaVariable input(
            DeviceTensor::from_host(
                {-3.0f, -1.0f, 0.0f, 2.0f, 5.0f},
                1, 5
            )
        );

        auto output = input.relu();

        expect_values(
            output.value().to_host(),
            {0.0f, 0.0f, 0.0f, 2.0f, 5.0f}
        );

        output.backward(
            DeviceTensor::from_host(
                {1.0f, 2.0f, 3.0f, 4.0f, 5.0f},
                1, 5
            )
        );

        if (!input.grad())
        {
            throw std::runtime_error(
                "Missing ReLU gradient"
            );
        }

        expect_values(
            input.grad()->to_host(),
            {0.0f, 0.0f, 0.0f, 4.0f, 5.0f}
        );
    }

    std::vector<double> reference_norm(
        const std::vector<float>& input,
        std::size_t rows,
        std::size_t cols,
        double epsilon
    )
    {
        std::vector<double> output(rows * cols);

        for (std::size_t row = 0; row < rows; ++row)
        {
            double mean = 0.0;

            for (std::size_t col = 0; col < cols; ++col)
            {
                mean += input[row * cols + col];
            }

            mean /= static_cast<double>(cols);

            double variance = 0.0;

            for (std::size_t col = 0; col < cols; ++col)
            {
                const double difference =
                    input[row * cols + col] - mean;

                variance += difference * difference;
            }

            variance /= static_cast<double>(cols);

            const double inverse_std =
                1.0 / std::sqrt(variance + epsilon);

            for (std::size_t col = 0; col < cols; ++col)
            {
                output[row * cols + col] =
                    (input[row * cols + col] - mean) *
                    inverse_std;
            }
        }

        return output;
    }

    void test_norm_forward()
    {
        const std::vector<float> values = {
            1.0f, 2.0f, 3.0f,
            4.0f, 4.0f, 4.0f
        };

        CudaVariable input(
            DeviceTensor::from_host(values, 2, 3)
        );

        constexpr float epsilon = 0.00001f;

        auto output = input.layer_norm(epsilon);

        const auto expected =
            reference_norm(values, 2, 3, epsilon);

        const auto actual =
            output.value().to_host();

        if (actual.size() != expected.size())
        {
            throw std::runtime_error(
                "Normalization size mismatch"
            );
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) > 1e-5)
            {
                throw std::runtime_error(
                    "Normalization forward mismatch"
                );
            }
        }
    }

    double norm_objective(
        const std::vector<float>& input,
        const std::vector<float>& seed,
        float epsilon
    )
    {
        const auto normalized =
            reference_norm(
                input,
                2,
                3,
                epsilon
            );

        double result = 0.0;

        for (
            std::size_t i = 0;
            i < normalized.size();
            ++i
        )
        {
            result += normalized[i] * seed[i];
        }

        return result;
    }

    void test_norm_gradient()
    {
        std::vector<float> values = {
            0.2f, -0.4f, 0.7f,
            1.1f, 0.3f, -0.8f
        };

        const std::vector<float> seed = {
            0.7f, -0.3f, 0.2f,
            1.1f, -0.6f, 0.4f
        };

        constexpr float epsilon = 0.00001f;
        constexpr float step = 0.001f;

        CudaVariable input(
            DeviceTensor::from_host(values, 2, 3)
        );

        auto output = input.layer_norm(epsilon);

        output.backward(
            DeviceTensor::from_host(seed, 2, 3)
        );

        if (!input.grad())
        {
            throw std::runtime_error(
                "Missing normalization gradient"
            );
        }

        const auto actual =
            input.grad()->to_host();

        if (actual.size() != values.size())
        {
            throw std::runtime_error(
                "Normalization gradient size mismatch"
            );
        }

        for (
            std::size_t i = 0;
            i < values.size();
            ++i
        )
        {
            const float original = values[i];

            values[i] = original + step;

            const float upper = values[i];

            const double plus =
                norm_objective(values, seed, epsilon);

            values[i] = original - step;

            const float lower = values[i];

            const double minus =
                norm_objective(values, seed, epsilon);

            values[i] = original;

            const double numerical =
                (plus - minus) /
                (static_cast<double>(upper) - lower);

            const double tolerance =
                0.0005 + 0.001 * std::abs(numerical);

            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - numerical) >
                    tolerance)
            {
                throw std::runtime_error(
                    "Normalization numerical gradient failed"
                );
            }
        }
    }

    void test_single_feature()
    {
        CudaVariable input(
            DeviceTensor::from_host(
                {2.0f, -5.0f},
                2, 1
            )
        );

        auto output = input.layer_norm();

        expect_values(
            output.value().to_host(),
            {0.0f, 0.0f}
        );

        output.backward(
            DeviceTensor::from_host(
                {1.0f, 2.0f},
                2, 1
            )
        );

        if (!input.grad())
        {
            throw std::runtime_error(
                "Missing single-feature gradient"
            );
        }

        expect_values(
            input.grad()->to_host(),
            {0.0f, 0.0f}
        );
    }

    void test_operation_chain()
    {
        CudaVariable input(
            DeviceTensor::from_host(
                {-2.0f, 0.5f, 1.0f},
                1, 3
            )
        );

        auto normalized = input.layer_norm();

        auto activated = normalized.relu();

        activated.backward(
            DeviceTensor::from_host(
                {1.0f, 2.0f, 3.0f},
                1, 3
            )
        );

        if (!input.grad())
        {
            throw std::runtime_error(
                "Missing chained gradient"
            );
        }

        const auto gradient =
            input.grad()->to_host();

        for (float value : gradient)
        {
            if (!std::isfinite(value))
            {
                throw std::runtime_error(
                    "Non-finite chained gradient"
                );
            }
        }
    }

    void test_wide_rows()
    {
        constexpr std::size_t cols = 513;

        std::vector<float> values(cols);

        for (std::size_t i = 0; i < cols; ++i)
        {
            values[i] =
                static_cast<float>(
                    static_cast<int>(i % 17) - 8
                );
        }

        CudaVariable input(
            DeviceTensor::from_host(values, 1, cols)
        );

        auto output = input.layer_norm();

        const auto actual =
            output.value().to_host();

        const auto expected =
            reference_norm(values, 1, cols, 0.00001f);

        for (std::size_t i = 0; i < cols; ++i)
        {
            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) > 1e-5)
            {
                throw std::runtime_error(
                    "Wide row normalization failed"
                );
            }
        }

        output.backward(
            DeviceTensor::from_host(
                std::vector<float>(cols, 1.0f),
                1, cols
            )
        );

        if (!input.grad())
        {
            throw std::runtime_error(
                "Missing wide row gradient"
            );
        }

        expect_values(
            input.grad()->to_host(),
            std::vector<float>(cols, 0.0f),
            1e-5f
        );
    }

    void test_invalid_epsilon()
    {
        CudaVariable input(
            DeviceTensor::from_host(
                {1.0f, 2.0f},
                1, 2
            )
        );

        bool rejected = false;

        try
        {
            auto result = input.layer_norm(0.0f);
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Invalid epsilon was accepted"
            );
        }
    }

    void test_empty_rows()
    {
        CudaVariable input(
            DeviceTensor(0, 3)
        );

        auto output = input.layer_norm().relu();

        if (!output.value().to_host().empty())
        {
            throw std::runtime_error(
                "Empty tensor output is incorrect"
            );
        }

        output.backward(DeviceTensor(0, 3));

        if (!input.grad() ||
            !input.grad()->to_host().empty())
        {
            throw std::runtime_error(
                "Empty tensor backward failed"
            );
        }
    }
}

int main()
{
    try
    {
        test_relu();
        test_norm_forward();
        test_norm_gradient();
        test_single_feature();
        test_operation_chain();
        test_wide_rows();
        test_invalid_epsilon();
        test_empty_rows();

        std::cout
            << "CUDA activation tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA activation test error: "
            << error.what() << '\n';

        return 1;
    }
}