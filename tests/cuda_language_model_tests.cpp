#include "language/cuda_transformer.hpp"

#include "tokenizer/byte_tokenizer.hpp"

#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>

int main()
{
    try
    {
        igris::language::TransformerConfig config;
        config.context_length = 8;
        config.model_dimension = 8;
        config.heads = 2;
        config.hidden_dimension = 16;
        config.layers = 1;
        config.seed = 17;

        igris::language::Transformer cpu_model(config);
        igris::language::CudaTransformer gpu_model(cpu_model);

        igris::tokenizer::ByteTokenizer tokenizer;
        const auto tokens = tokenizer.encode("hello");

        const auto cpu_logits = cpu_model.forward(tokens);
         auto gpu_logits = gpu_model.forward(tokens);

        if (gpu_logits.value().rows() != tokens.size() ||
            gpu_logits.value().cols() !=
                igris::tokenizer::ByteTokenizer::VOCAB_SIZE)
        {
            throw std::runtime_error(
                "CUDA Transformer output shape mismatch"
            );
        }

        const auto cpu_values = cpu_logits.data();
        const auto gpu_values = gpu_logits.value().to_host();

        if (cpu_values.size() != gpu_values.size())
        {
            throw std::runtime_error(
                "CPU and GPU output sizes differ"
            );
        }

        for (std::size_t i = 0; i < gpu_values.size(); ++i)
        {
            if (!std::isfinite(gpu_values[i]) ||
                std::abs(cpu_values[i] - gpu_values[i]) > 0.02f)
            {
                throw std::runtime_error(
                    "CPU and GPU Transformer outputs differ"
                );
            }
        }

        std::vector<float> seed_values(gpu_values.size(), 0.0f);

        for (std::size_t row = 0; row < tokens.size(); ++row)
        {
            seed_values[
                row *
                igris::tokenizer::ByteTokenizer::VOCAB_SIZE +
                tokens[row]
            ] = 1.0f;
        }

        gpu_logits.backward(
            igris::cuda_backend::DeviceTensor::from_host(
                seed_values,
                tokens.size(),
                igris::tokenizer::ByteTokenizer::VOCAB_SIZE
            )
        );

        auto parameters = gpu_model.parameters();

        if (parameters.empty())
        {
            throw std::runtime_error(
                "CUDA Transformer has no parameters"
            );
        }

        for (const auto* parameter : parameters)
        {
            if (parameter->grad() == nullptr)
            {
                throw std::runtime_error(
                    "CUDA Transformer parameter gradient missing"
                );
            }
        }

        gpu_model.sgd_step(0.00001f);

        std::cout
            << "CUDA language-model integration tests passed.\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr
            << "CUDA language-model test error: "
            << error.what() << '\n';

        return 1;
    }
}