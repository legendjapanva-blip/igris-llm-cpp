#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace igris::cuda_backend
{
    struct DeviceInfo
    {
        int index;
        std::string name;
        int compute_major;
        int compute_minor;
        std::size_t total_memory;
        std::size_t free_memory;
    };

    std::vector<DeviceInfo> get_devices();

    std::vector<float> vector_add(
        const std::vector<float>& a,
        const std::vector<float>& b
    );
}