#include "engine/cuda/cuda_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace igris::cuda_backend
{
    namespace
    {
        void check_cuda(cudaError_t result, const char* operation)
        {
            if (result != cudaSuccess)
            {
                throw std::runtime_error(
                    std::string(operation) + ": " +
                    cudaGetErrorString(result)
                );
            }
        }

        class DeviceBuffer
        {
        public:
            explicit DeviceBuffer(std::size_t bytes)
            {
                check_cuda(
                    cudaMalloc(
                        reinterpret_cast<void**>(&data_),
                        bytes
                    ),
                    "cudaMalloc"
                );
            }

            ~DeviceBuffer()
            {
                if (data_ != nullptr)
                {
                    cudaFree(data_);
                }
            }

            DeviceBuffer(const DeviceBuffer&) = delete;
            DeviceBuffer& operator=(const DeviceBuffer&) = delete;

            float* data() const noexcept
            {
                return data_;
            }

        private:
            float* data_ = nullptr;
        };

        __global__ void vector_add_kernel(
            const float* a,
            const float* b,
            float* output,
            std::size_t count)
        {
            const std::size_t start =
                static_cast<std::size_t>(blockIdx.x) *
                blockDim.x + threadIdx.x;

            const std::size_t stride =
                static_cast<std::size_t>(blockDim.x) *
                gridDim.x;

            for (std::size_t i = start; i < count; i += stride)
            {
                output[i] = a[i] + b[i];
            }
        }
    }

    std::vector<DeviceInfo> get_devices()
    {
        int count = 0;
        check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");

        int original_device = 0;

        if (count > 0)
        {
            check_cuda(
                cudaGetDevice(&original_device),
                "cudaGetDevice"
            );
        }

        std::vector<DeviceInfo> devices;

        try
        {
            for (int i = 0; i < count; ++i)
            {
                cudaDeviceProp properties{};
                std::size_t free_bytes = 0;
                std::size_t total_bytes = 0;

                check_cuda(
                    cudaGetDeviceProperties(&properties, i),
                    "cudaGetDeviceProperties"
                );

                check_cuda(
                    cudaSetDevice(i),
                    "cudaSetDevice"
                );

                check_cuda(
                    cudaMemGetInfo(&free_bytes, &total_bytes),
                    "cudaMemGetInfo"
                );

                devices.push_back(DeviceInfo{
                    i,
                    properties.name,
                    properties.major,
                    properties.minor,
                    total_bytes,
                    free_bytes
                });
            }
        }
        catch (...)
        {
            if (count > 0)
            {
                cudaSetDevice(original_device);
            }
            throw;
        }

        if (count > 0)
        {
            check_cuda(
                cudaSetDevice(original_device),
                "Restore CUDA device"
            );
        }

        return devices;
    }

    std::vector<float> vector_add(
        const std::vector<float>& a,
        const std::vector<float>& b)
    {
        if (a.size() != b.size())
        {
            throw std::invalid_argument(
                "Vector sizes must match"
            );
        }

        const std::size_t count = a.size();

        if (count == 0)
        {
            return {};
        }

        if (count >
            std::numeric_limits<std::size_t>::max() / sizeof(float))
        {
            throw std::length_error("Vector size overflow");
        }

        const std::size_t bytes = count * sizeof(float);

        std::vector<float> result(count);

        DeviceBuffer device_a(bytes);
        DeviceBuffer device_b(bytes);
        DeviceBuffer device_output(bytes);

        check_cuda(
            cudaMemcpy(
                device_a.data(),
                a.data(),
                bytes,
                cudaMemcpyHostToDevice
            ),
            "Copy input A"
        );

        check_cuda(
            cudaMemcpy(
                device_b.data(),
                b.data(),
                bytes,
                cudaMemcpyHostToDevice
            ),
            "Copy input B"
        );

        constexpr unsigned int threads = 256;

        const std::size_t required_blocks =
            1 + (count - 1) / threads;

        const unsigned int blocks =
            static_cast<unsigned int>(
                std::min<std::size_t>(required_blocks, 65535)
            );

        vector_add_kernel<<<blocks, threads>>>(
            device_a.data(),
            device_b.data(),
            device_output.data(),
            count
        );

        check_cuda(
            cudaGetLastError(),
            "Launch vector_add_kernel"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "Execute vector_add_kernel"
        );

        check_cuda(
            cudaMemcpy(
                result.data(),
                device_output.data(),
                bytes,
                cudaMemcpyDeviceToHost
            ),
            "Copy result"
        );

        return result;
    }
}