#include "engine/cuda/cuda_backend.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

int main()
{
    try
    {
        const auto devices =
            igris::cuda_backend::get_devices();

        if (devices.empty())
        {
            std::cerr << "No CUDA devices found.\n";
            return 1;
        }

        constexpr double bytes_per_mib = 1024.0 * 1024.0;

        for (const auto& device : devices)
        {
            std::cout
                << "CUDA device: " << device.name << '\n'
                << "Compute capability: "
                << device.compute_major << '.'
                << device.compute_minor << '\n'
                << "Total VRAM: "
                << device.total_memory / bytes_per_mib
                << " MiB\n"
                << "Free VRAM: "
                << device.free_memory / bytes_per_mib
                << " MiB\n";
        }

        const auto empty =
            igris::cuda_backend::vector_add({}, {});

        if (!empty.empty())
        {
            throw std::runtime_error("Empty vector test failed");
        }

        bool rejected_mismatch = false;

        try
        {
            igris::cuda_backend::vector_add(
                {1.0f}, {1.0f, 2.0f}
            );
        }
        catch (const std::invalid_argument&)
        {
            rejected_mismatch = true;
        }

        if (!rejected_mismatch)
        {
            throw std::runtime_error("Size validation failed");
        }

        constexpr std::size_t count = 100003;

        std::vector<float> a(count);
        std::vector<float> b(count);

        for (std::size_t i = 0; i < count; ++i)
        {
            a[i] = static_cast<float>(i % 100) * 0.25f;
            b[i] = static_cast<float>(i % 37) * -0.5f;
        }

        const auto result =
            igris::cuda_backend::vector_add(a, b);

        if (result.size() != count)
        {
            throw std::runtime_error("Result size mismatch");
        }

        for (std::size_t i = 0; i < count; ++i)
        {
            const float expected = a[i] + b[i];

            if (!std::isfinite(result[i]) ||
                std::abs(result[i] - expected) > 1e-6f)
            {
                throw std::runtime_error(
                    "GPU numerical comparison failed"
                );
            }
        }

        std::cout << "CUDA backend tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "CUDA test error: "
                  << error.what() << '\n';
        return 1;
    }
}