#include "language/cuda_transformer.hpp"

#include "engine/tensor/tensor.hpp"
#include "tokenizer/byte_tokenizer.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace igris::language
{
    namespace
    {
        using igris::engine::Tensor;
        using igris::engine::Variable;
        using igris::cuda_backend::CudaVariable;
        using igris::cuda_backend::DeviceTensor;
        using igris::tokenizer::TokenId;

        DeviceTensor upload_parameter(const Variable& parameter)
        {
            const Tensor& tensor = parameter.data();

            if (tensor.dimensions() != 2)
            {
                throw std::invalid_argument(
                    "CUDA Transformer parameters must be matrices"
                );
            }

            const std::size_t rows = tensor.shape()[0];
            const std::size_t cols = tensor.shape()[1];

            std::vector<float> values(tensor.size());

            for (std::size_t i = 0; i < tensor.size(); ++i)
            {
                values[i] = tensor[i];
            }

            return DeviceTensor::from_host(
                values,
                rows,
                cols
            );
        }

        DeviceTensor make_one_hot(
            std::span<const TokenId> ids,
            std::size_t rows,
            std::size_t columns
        )
        {
            if (ids.size() != rows)
            {
                throw std::invalid_argument(
                    "One-hot row count does not match token count"
                );
            }

            if (rows != 0 &&
                columns >
                    static_cast<std::size_t>(-1) / rows)
            {
                throw std::length_error(
                    "One-hot matrix size overflow"
                );
            }

            std::vector<float> values(rows * columns, 0.0f);

            for (std::size_t row = 0; row < rows; ++row)
            {
                if (ids[row] >= columns)
                {
                    throw std::out_of_range(
                        "Token ID is outside the vocabulary"
                    );
                }

                values[row * columns + ids[row]] = 1.0f;
            }

            return DeviceTensor::from_host(
                values,
                rows,
                columns
            );
        }

        std::vector<TokenId> make_positions(std::size_t count)
        {
            std::vector<TokenId> positions(count);

            for (std::size_t i = 0; i < count; ++i)
            {
                positions[i] = static_cast<TokenId>(i);
            }

            return positions;
        }
    }

    CudaTransformer::CudaTransformer(Transformer& cpu_model)
        : config_(cpu_model.config())
    {
        auto cpu_parameters = cpu_model.parameters();

        parameters_.reserve(cpu_parameters.size());

        for (const Variable* parameter : cpu_parameters)
        {
            parameters_.emplace_back(
                upload_parameter(*parameter),
                true
            );
        }

        const std::size_t expected =
            2 + config_.layers * 6 + 1;

        if (parameters_.size() != expected)
        {
            throw std::runtime_error(
                "Unexpected CPU Transformer parameter count"
            );
        }
    }

    igris::cuda_backend::CudaVariable CudaTransformer::forward(
        std::span<const TokenId> tokens
    ) const
    {
        using igris::cuda_backend::CudaVariable;
        using igris::cuda_backend::add;
        using igris::cuda_backend::causal_attention;
        using igris::cuda_backend::matmul;

        if (tokens.empty() ||
            tokens.size() > config_.context_length)
        {
            throw std::invalid_argument(
                "Token sequence does not fit CUDA context"
            );
        }

        const std::size_t length = tokens.size();

        CudaVariable token_rows(
            make_one_hot(
                tokens,
                length,
                igris::tokenizer::ByteTokenizer::VOCAB_SIZE
            ),
            false
        );

        const auto positions = make_positions(length);

        CudaVariable position_rows(
            make_one_hot(
                positions,
                length,
                config_.context_length
            ),
            false
        );

        CudaVariable x = add(
            matmul(token_rows, parameters_.at(0)),
            matmul(position_rows, parameters_.at(1))
        );

        for (std::size_t layer = 0;
             layer < config_.layers;
             ++layer)
        {
            const std::size_t base = 2 + layer * 6;

            CudaVariable normalized = x.layer_norm();

            CudaVariable query =
                matmul(normalized, parameters_.at(base));

            CudaVariable key =
                matmul(normalized, parameters_.at(base + 1));

            CudaVariable value =
                matmul(normalized, parameters_.at(base + 2));

            CudaVariable attended = causal_attention(
                query,
                key,
                value,
                config_.heads
            );

            x = add(
                x,
                matmul(attended, parameters_.at(base + 3))
            );

            CudaVariable feed_input = x.layer_norm();

            CudaVariable hidden =
                matmul(feed_input, parameters_.at(base + 4))
                    .relu();

            x = add(
                x,
                matmul(hidden, parameters_.at(base + 5))
            );
        }

        CudaVariable normalized = x.layer_norm();

        const std::size_t output_index =
            2 + config_.layers * 6;

        return matmul(
            normalized,
            parameters_.at(output_index)
        );
    }

    std::vector<igris::cuda_backend::CudaVariable*>
    CudaTransformer::parameters()
    {
        std::vector<igris::cuda_backend::CudaVariable*> result;

        result.reserve(parameters_.size());

        for (auto& parameter : parameters_)
        {
            result.push_back(&parameter);
        }

        return result;
    }

    const TransformerConfig& CudaTransformer::config() const noexcept
    {
        return config_;
    }

    void CudaTransformer::copy_to_cpu(
        Transformer& cpu_model
    ) const
    {
        if (cpu_model.config().layers != config_.layers ||
            cpu_model.config().model_dimension !=
                config_.model_dimension ||
            cpu_model.config().heads != config_.heads ||
            cpu_model.config().hidden_dimension !=
                config_.hidden_dimension ||
            cpu_model.config().context_length !=
                config_.context_length)
        {
            throw std::invalid_argument(
                "CPU model configuration does not match CUDA model"
            );
        }

        auto cpu_parameters = cpu_model.parameters();

        if (cpu_parameters.size() != parameters_.size())
        {
            throw std::invalid_argument(
                "CPU and CUDA parameter counts differ"
            );
        }

        for (std::size_t p = 0; p < parameters_.size(); ++p)
        {
            const auto& shape =
                cpu_parameters[p]->data().shape();

            if (shape.size() != 2 ||
                parameters_[p].value().rows() != shape[0] ||
                parameters_[p].value().cols() != shape[1])
            {
                throw std::invalid_argument(
                    "CPU and CUDA parameter shapes differ"
                );
            }

            const auto values =
                parameters_[p].value().to_host();

            Tensor replacement(shape);

            if (values.size() != replacement.size())
            {
                throw std::runtime_error(
                    "Downloaded parameter size mismatch"
                );
            }

            for (std::size_t i = 0; i < values.size(); ++i)
            {
                replacement[i] = values[i];
            }

            *cpu_parameters[p] = Variable(replacement);
        }
    }

    void CudaTransformer::sgd_step(float learning_rate)
    {
        for (auto& parameter : parameters_)
        {
            parameter.sgd_step(learning_rate);
        }
    }
}