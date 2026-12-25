#pragma once

#include "tokenizer/byte_tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace igris::language
{
    struct SftExample
    {
        std::string prompt;
        std::string response;
    };

    struct SftSequence
    {
        std::vector<igris::tokenizer::TokenId> input;
        std::vector<igris::tokenizer::TokenId> targets;
        std::vector<std::uint8_t> supervised;
    };

    struct SftLossGradient
    {
        double loss = 0.0;
        std::vector<float> gradient;
    };

    std::vector<SftExample> load_sft_examples(
        const std::filesystem::path& path
    );

    SftSequence encode_sft_example(
        const SftExample& example,
        std::size_t context_length,
        const igris::tokenizer::ByteTokenizer& tokenizer
    );

    SftLossGradient masked_cross_entropy(
        std::span<const float> logits,
        std::size_t rows,
        std::size_t vocabulary,
        std::span<const igris::tokenizer::TokenId> targets,
        std::span<const std::uint8_t> supervised
    );
}