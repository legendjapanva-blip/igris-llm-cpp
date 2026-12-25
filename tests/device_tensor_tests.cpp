#include "engine/cuda/device_tensor.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    using igris::cuda_backend::DeviceTensor;
    using igris::cuda_backend::add;
    using igris::cuda_backend::matmul;

    void expect_values(
        const std::vector<float>& actual,
        const std::vector<float>& expected
    )
    {
        if (actual.size() != expected.size())
        {
            throw std::runtime_error("Size mismatch");
        }

        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            const float tolerance =
                1e-5f + 1e-4f * std::abs(expected[i]);

            if (!std::isfinite(actual[i]) ||
                std::abs(actual[i] - expected[i]) > tolerance)
            {
                throw std::runtime_error("Value mismatch");
            }
        }
    }

    void test_upload_download()
    {
        const std::vector<float> values = {
            1.0f, 2.0f, 3.0f,
            4.0f, 5.0f, 6.0f
        };

        auto tensor = DeviceTensor::from_host(values, 2, 3);

        if (tensor.rows() != 2 ||
            tensor.cols() != 3 ||
            tensor.size() != 6)
        {
            throw std::runtime_error("Tensor shape mismatch");
        }

        expect_values(tensor.to_host(), values);
    }

    void test_zero_initialization()
    {
        DeviceTensor tensor(2, 3);

        expect_values(
            tensor.to_host(),
            std::vector<float>(6, 0.0f)
        );
    }

    void test_addition()
    {
        auto a = DeviceTensor::from_host(
            {1.0f, 2.0f, 3.0f, 4.0f},
            2, 2
        );

        auto b = DeviceTensor::from_host(
            {5.0f, 6.0f, 7.0f, 8.0f},
            2, 2
        );

        auto result = add(a, b);

        expect_values(
            result.to_host(),
            {6.0f, 8.0f, 10.0f, 12.0f}
        );

        expect_values(
            a.to_host(),
            {1.0f, 2.0f, 3.0f, 4.0f}
        );
    }

    void test_matmul()
    {
        auto a = DeviceTensor::from_host(
            {1.0f, 2.0f, 3.0f,
             4.0f, 5.0f, 6.0f},
            2, 3
        );

        auto b = DeviceTensor::from_host(
            {7.0f, 8.0f,
             9.0f, 10.0f,
             11.0f, 12.0f},
            3, 2
        );

        auto result = matmul(a, b);

        expect_values(
            result.to_host(),
            {58.0f, 64.0f, 139.0f, 154.0f}
        );
    }

    void test_gpu_chain()
    {
        auto a = DeviceTensor::from_host(
            {1.0f, 2.0f, 3.0f, 4.0f},
            2, 2
        );

        auto b = DeviceTensor::from_host(
            {2.0f, 0.0f, 0.0f, 2.0f},
            2, 2
        );

        auto sum = add(a, b);
        auto product = matmul(sum, b);
        auto final = add(product, a);

        expect_values(
            final.to_host(),
            {7.0f, 6.0f, 9.0f, 16.0f}
        );
    }

    void test_partial_tiles()
    {
        constexpr std::size_t rows = 17;
        constexpr std::size_t inner = 19;
        constexpr std::size_t cols = 21;

        auto a = DeviceTensor::from_host(
            std::vector<float>(rows * inner, 1.0f),
            rows, inner
        );

        auto b = DeviceTensor::from_host(
            std::vector<float>(inner * cols, 2.0f),
            inner, cols
        );

        auto result = matmul(a, b);

        expect_values(
            result.to_host(),
            std::vector<float>(rows * cols, 38.0f)
        );
    }

    void test_empty_tensors()
    {
        DeviceTensor a(3, 0);
        DeviceTensor b(0, 4);

        auto result = matmul(a, b);

        expect_values(
            result.to_host(),
            std::vector<float>(12, 0.0f)
        );

        DeviceTensor empty(0, 2);
        auto sum = add(empty, empty);

        if (!sum.to_host().empty())
        {
            throw std::runtime_error("Empty tensor test failed");
        }
    }

    void test_move()
    {
        auto original = DeviceTensor::from_host(
            {1.0f, 2.0f},
            1, 2
        );

        auto moved = std::move(original);

        expect_values(moved.to_host(), {1.0f, 2.0f});

        if (original.device_index() != -1)
        {
            throw std::runtime_error("Move ownership failed");
        }

        DeviceTensor destination(1, 1);
        destination = std::move(moved);

        expect_values(destination.to_host(), {1.0f, 2.0f});
    }

    void test_invalid_shapes()
    {
        DeviceTensor a(2, 3);
        DeviceTensor b(4, 2);

        bool addition_rejected = false;
        bool matmul_rejected = false;
        bool upload_rejected = false;

        try
        {
            auto result = add(a, b);
        }
        catch (const std::invalid_argument&)
        {
            addition_rejected = true;
        }

        try
        {
            auto result = matmul(a, b);
        }
        catch (const std::invalid_argument&)
        {
            matmul_rejected = true;
        }

        try
        {
            auto result = DeviceTensor::from_host(
                {1.0f}, 2, 2
            );
        }
        catch (const std::invalid_argument&)
        {
            upload_rejected = true;
        }

        if (!addition_rejected ||
            !matmul_rejected ||
            !upload_rejected)
        {
            throw std::runtime_error(
                "Invalid shapes were accepted"
            );
        }
    }

    void test_overflow()
    {
        bool rejected = false;

        try
        {
            DeviceTensor tensor(
                std::numeric_limits<std::size_t>::max(),
                2
            );
        }
        catch (const std::length_error&)
        {
            rejected = true;
        }

        if (!rejected)
        {
            throw std::runtime_error("Overflow was accepted");
        }
    }
}

int main()
{
    try
    {
        test_upload_download();
        test_zero_initialization();
        test_addition();
        test_matmul();
        test_gpu_chain();
        test_partial_tiles();
        test_empty_tensors();
        test_move();
        test_invalid_shapes();
        test_overflow();

        std::cout << "Persistent GPU tensor tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "GPU tensor test error: "
            << error.what() << '\n';

        return 1;
    }
}