#include "model/layers/cuda_linear.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace igris::cuda_backend
{
    namespace
    {
        DeviceTensor initialize_weights(
            std::size_t input_features,
            std::size_t output_features,
            unsigned int seed
        )
        {
            if (input_features == 0 ||
                output_features == 0)
            {
                throw std::invalid_argument(
                    "Linear dimensions must be positive"
                );
            }

            if (input_features >
                std::numeric_limits<std::size_t>::max() /
                    output_features)
            {
                throw std::length_error(
                    "Linear weight size overflow"
                );
            }

            const std::size_t count =
                input_features * output_features;

            const double fan_in =
                static_cast<double>(input_features);

            const double fan_out =
                static_cast<double>(output_features);

            const float limit =
                static_cast<float>(
                    std::sqrt(6.0 / (fan_in + fan_out))
                );

            std::mt19937 generator(seed);

            std::uniform_real_distribution<float> distribution(
                -limit,
                limit
            );

            std::vector<float> values(count);

            for (float& value : values)
            {
                value = distribution(generator);
            }

            return DeviceTensor::from_host(
                values,
                input_features,
                output_features
            );
        }

        DeviceTensor initialize_bias(
            std::size_t output_features
        )
        {
            return DeviceTensor::from_host(
                std::vector<float>(
                    output_features,
                    0.0f
                ),
                1,
                output_features
            );
        }
    }

    CudaLinear::CudaLinear(
        std::size_t input_features,
        std::size_t output_features,
        unsigned int seed
    )
        : input_features_(input_features),
          output_features_(output_features),
          weights_(
              initialize_weights(
                  input_features,
                  output_features,
                  seed
              ),
              true
          ),
          bias_(
              initialize_bias(output_features),
              true
          )
    {
    }

    CudaVariable CudaLinear::forward(
        const CudaVariable& input
    ) const
    {
        if (input.value().rows() != 1 ||
            input.value().cols() != input_features_)
        {
            throw std::invalid_argument(
                "CUDA Linear input must have shape "
                "{1, input_features}"
            );
        }

        CudaVariable projected =
            matmul(input, weights_);

        return add(projected, bias_);
    }

    CudaVariable& CudaLinear::weights() noexcept
    {
        return weights_;
    }

    CudaVariable& CudaLinear::bias() noexcept
    {
        return bias_;
    }

    const CudaVariable& CudaLinear::weights() const noexcept
    {
        return weights_;
    }

    const CudaVariable& CudaLinear::bias() const noexcept
    {
        return bias_;
    }

    std::size_t CudaLinear::input_features() const noexcept
    {
        return input_features_;
    }

    std::size_t CudaLinear::output_features() const noexcept
    {
        return output_features_;
    }

    void CudaLinear::sgd_step(float learning_rate)
    {
        weights_.sgd_step(learning_rate);
        bias_.sgd_step(learning_rate);
    }
}