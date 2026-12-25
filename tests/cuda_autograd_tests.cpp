#include "engine/cuda/cuda_autograd.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    using igris::cuda_backend::CudaVariable;
    using igris::cuda_backend::DeviceTensor;
    using igris::cuda_backend::add;
    using igris::cuda_backend::matmul;
    using igris::cuda_backend::transpose;

    void expect_values(
        const std::vector<float>& actual,
        const std::vector<float>& expected,
        float tolerance = 1e-5f
    )
    {
        if (actual.size() != expected.size())
        {
            throw std::runtime_error(
                "Gradient size mismatch"
            );
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) >
                    tolerance)
            {
                throw std::runtime_error(
                    "Numerical comparison failed"
                );
            }
        }
    }

    CudaVariable make_variable(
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

    void expect_gradient(
        const CudaVariable& variable,
        const std::vector<float>& expected,
        float tolerance = 1e-5f
    )
    {
        if (variable.grad() == nullptr)
        {
            throw std::runtime_error(
                "Expected gradient is missing"
            );
        }

        expect_values(
            variable.grad()->to_host(),
            expected,
            tolerance
        );
    }

    void test_transpose()
    {
        auto input = DeviceTensor::from_host(
            {
                1.0f, 2.0f, 3.0f,
                4.0f, 5.0f, 6.0f
            },
            2, 3
        );

        auto result = transpose(input);

        if (result.rows() != 3 ||
            result.cols() != 2)
        {
            throw std::runtime_error(
                "Transpose shape mismatch"
            );
        }

        expect_values(
            result.to_host(),
            {
                1.0f, 4.0f,
                2.0f, 5.0f,
                3.0f, 6.0f
            }
        );

        auto copy = input.clone();

        expect_values(
            copy.to_host(),
            input.to_host()
        );
    }

    void test_add_backward()
    {
        auto a = make_variable(
            {1.0f, 2.0f},
            1, 2
        );

        auto b = make_variable(
            {3.0f, 4.0f},
            1, 2
        );

        auto result = add(a, b);

        result.backward(
            DeviceTensor::from_host(
                {2.0f, 5.0f},
                1, 2
            )
        );

        expect_gradient(
            a,
            {2.0f, 5.0f}
        );

        expect_gradient(
            b,
            {2.0f, 5.0f}
        );
    }

    void test_shared_variable()
    {
        auto x = make_variable(
            {1.0f, 2.0f},
            1, 2
        );

        auto twice = add(x, x);

        auto result = add(twice, x);

        result.backward(
            DeviceTensor::from_host(
                {1.0f, 1.0f},
                1, 2
            )
        );

        expect_gradient(
            x,
            {3.0f, 3.0f}
        );
    }

    void test_matmul_backward()
    {
        auto a = make_variable(
            {
                1.0f, 2.0f, 3.0f,
                4.0f, 5.0f, 6.0f
            },
            2, 3
        );

        auto b = make_variable(
            {
                7.0f, 8.0f,
                9.0f, 10.0f,
                11.0f, 12.0f
            },
            3, 2
        );

        auto result = matmul(a, b);

        expect_values(
            result.value().to_host(),
            {58.0f, 64.0f, 139.0f, 154.0f}
        );

        result.backward(
            DeviceTensor::from_host(
                {
                    1.0f, 1.0f,
                    1.0f, 1.0f
                },
                2, 2
            )
        );

        expect_gradient(
            a,
            {
                15.0f, 19.0f, 23.0f,
                15.0f, 19.0f, 23.0f
            }
        );

        expect_gradient(
            b,
            {
                5.0f, 5.0f,
                7.0f, 7.0f,
                9.0f, 9.0f
            }
        );
    }

    double cpu_objective(
        const std::vector<float>& a,
        const std::vector<float>& b,
        const std::vector<float>& seed
    )
    {
        double result = 0.0;

        for (std::size_t row = 0; row < 2; ++row)
        {
            for (std::size_t col = 0; col < 2; ++col)
            {
                double sum = 0.0;

                for (std::size_t k = 0; k < 3; ++k)
                {
                    sum +=
                        static_cast<double>(
                            a[row * 3 + k]
                        ) *
                        static_cast<double>(
                            b[k * 2 + col]
                        );
                }

                result +=
                    sum * seed[row * 2 + col];
            }
        }

        return result;
    }

    void test_numerical_gradients()
    {
        std::vector<float> a_values = {
            0.2f, -0.4f, 0.7f,
            1.1f, 0.3f, -0.8f
        };

        std::vector<float> b_values = {
            0.5f, -0.2f,
            0.9f, 0.4f,
            -0.6f, 1.2f
        };

        const std::vector<float> seed = {
            0.7f, -0.3f,
            0.2f, 1.1f
        };

        auto a = make_variable(a_values, 2, 3);
        auto b = make_variable(b_values, 3, 2);

        auto result = matmul(a, b);

        result.backward(
            DeviceTensor::from_host(seed, 2, 2)
        );

        if (!a.grad() || !b.grad())
        {
            throw std::runtime_error(
                "Missing numerical test gradients"
            );
        }

        const auto a_grad = a.grad()->to_host();
        const auto b_grad = b.grad()->to_host();

        constexpr float epsilon = 1e-3f;
        constexpr double tolerance = 5e-4;

        for (
            std::size_t i = 0;
            i < a_values.size();
            ++i
        )
        {
            const float original = a_values[i];

            a_values[i] = original + epsilon;

            const double plus =
                cpu_objective(a_values, b_values, seed);

            const float upper = a_values[i];

            a_values[i] = original - epsilon;

            const double minus =
                cpu_objective(a_values, b_values, seed);

            const float lower = a_values[i];

            a_values[i] = original;

            const double numerical =
                (plus - minus) /
                (static_cast<double>(upper) - lower);

            if (!std::isfinite(a_grad[i]) ||
                std::abs(a_grad[i] - numerical) >
                    tolerance)
            {
                throw std::runtime_error(
                    "Numerical gradient A failed"
                );
            }
        }

        for (
            std::size_t i = 0;
            i < b_values.size();
            ++i
        )
        {
            const float original = b_values[i];

            b_values[i] = original + epsilon;

            const double plus =
                cpu_objective(a_values, b_values, seed);

            const float upper = b_values[i];

            b_values[i] = original - epsilon;

            const double minus =
                cpu_objective(a_values, b_values, seed);

            const float lower = b_values[i];

            b_values[i] = original;

            const double numerical =
                (plus - minus) /
                (static_cast<double>(upper) - lower);

            if (!std::isfinite(b_grad[i]) ||
                std::abs(b_grad[i] - numerical) >
                    tolerance)
            {
                throw std::runtime_error(
                    "Numerical gradient B failed"
                );
            }
        }
    }

    void test_constant_variable()
    {
        auto a = make_variable(
            {2.0f},
            1, 1,
            true
        );

        auto b = make_variable(
            {3.0f},
            1, 1,
            false
        );

        auto result = matmul(a, b);

        result.backward();

        expect_gradient(a, {3.0f});

        if (b.grad() != nullptr)
        {
            throw std::runtime_error(
                "Constant received a gradient"
            );
        }
    }

    void test_repeated_backward()
    {
        auto x = make_variable(
            {2.0f},
            1, 1
        );

        auto result = add(x, x);

        result.backward();

        expect_gradient(x, {2.0f});

        result.backward();

        expect_gradient(x, {2.0f});
    }

    void test_invalid_seed()
    {
        auto x = make_variable(
            {1.0f, 2.0f},
            1, 2
        );

        bool rejected = false;

        try
        {
            x.backward(
                DeviceTensor::from_host(
                    {1.0f},
                    1, 1
                )
            );
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Invalid gradient seed was accepted"
            );
        }
    }
}

int main()
{
    try
    {
        test_transpose();
        test_add_backward();
        test_shared_variable();
        test_matmul_backward();
        test_numerical_gradients();
        test_constant_variable();
        test_repeated_backward();
        test_invalid_seed();

        std::cout
            << "CUDA autograd tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA autograd test error: "
            << error.what() << '\n';

        return 1;
    }
}