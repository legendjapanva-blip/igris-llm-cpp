#include "engine/cuda/cuda_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
    std::vector<double> cpu_matrix_multiply(
        const std::vector<float>& a,
        const std::vector<float>& b,
        std::size_t rows,
        std::size_t inner,
        std::size_t cols
    )
    {
        std::vector<double> result(rows * cols, 0.0);

        for (std::size_t row = 0; row < rows; ++row)
        {
            for (std::size_t col = 0; col < cols; ++col)
            {
                double sum = 0.0;

                for (std::size_t k = 0; k < inner; ++k)
                {
                    sum +=
                        static_cast<double>(a[row * inner + k]) *
                        static_cast<double>(b[k * cols + col]);
                }

                result[row * cols + col] = sum;
            }
        }

        return result;
    }

    void test_matrix_shape(
        std::size_t rows,
        std::size_t inner,
        std::size_t cols
    )
    {
        std::vector<float> a(rows * inner);
        std::vector<float> b(inner * cols);

        for (std::size_t i = 0; i < a.size(); ++i)
        {
            a[i] =
                static_cast<float>(
                    static_cast<int>(i % 19) - 9
                ) / 10.0f;
        }

        for (std::size_t i = 0; i < b.size(); ++i)
        {
            b[i] =
                static_cast<float>(
                    static_cast<int>(i % 23) - 11
                ) / 10.0f;
        }

        const auto expected =
            cpu_matrix_multiply(a, b, rows, inner, cols);

        const auto actual =
            igris::cuda_backend::matrix_multiply(
                a, b, rows, inner, cols
            );

        if (actual.size() != expected.size())
        {
            throw std::runtime_error("Output size mismatch");
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            const double difference =
                std::abs(
                    static_cast<double>(actual[i]) - expected[i]
                );

            const double tolerance =
                1e-5 + 1e-4 * std::abs(expected[i]);

            if (!std::isfinite(actual[i]) ||
                difference > tolerance)
            {
                throw std::runtime_error(
                    "GPU and CPU results differ"
                );
            }
        }
    }

    void test_invalid_dimensions()
    {
        bool rejected = false;

        try
        {
            igris::cuda_backend::matrix_multiply(
                {1.0f},
                {2.0f},
                2,
                2,
                2
            );
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Invalid dimensions were accepted"
            );
        }
    }

    void test_overflow()
    {
        bool rejected = false;

        try
        {
            igris::cuda_backend::matrix_multiply(
                {},
                {},
                std::numeric_limits<std::size_t>::max(),
                2,
                2
            );
        }
        catch (const std::length_error&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error(
                "Matrix size overflow was accepted"
            );
        }
    }
}

int main()
{
    try
    {
        test_matrix_shape(1, 1, 1);
        test_matrix_shape(2, 3, 2);
        test_matrix_shape(16, 16, 16);
        test_matrix_shape(17, 31, 19);
        test_matrix_shape(32, 64, 32);
        test_matrix_shape(65, 33, 47);
        test_matrix_shape(128, 128, 128);

        test_matrix_shape(0, 3, 2);
        test_matrix_shape(3, 0, 4);
        test_matrix_shape(3, 2, 0);

        test_invalid_dimensions();
        test_overflow();

        std::cout
            << "CUDA matrix multiplication tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA matrix test error: "
            << error.what() << '\n';

        return 1;
    }
}