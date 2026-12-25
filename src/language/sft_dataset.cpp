#include "language/sft_dataset.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace igris::language
{
    std::vector<SftExample> load_sft_examples(
        const std::filesystem::path& path
    )
    {
        std::ifstream input(path, std::ios::binary);

        if (!input)
        {
            throw std::runtime_error(
                "Cannot open SFT dataset: " + path.string()
            );
        }

        std::vector<SftExample> examples;
        std::string line;
        std::size_t line_number = 0;

        while (std::getline(input, line))
        {
            ++line_number;

            if (!line.empty() && line.back() == '\r')
            {
                line.pop_back();
            }

            if (line.empty())
            {
                continue;
            }

            const std::size_t separator = line.find('\t');

            if (separator == std::string::npos ||
                line.find('\t', separator + 1) != std::string::npos)
            {
                throw std::runtime_error(
                    "SFT line " + std::to_string(line_number) +
                    " must contain exactly one tab."
                );
            }

            SftExample example{
                line.substr(0, separator),
                line.substr(separator + 1)
            };

            if (example.prompt.empty() || example.response.empty())
            {
                throw std::runtime_error(
                    "SFT line " + std::to_string(line_number) +
                    " has an empty prompt or response."
                );
            }

            examples.push_back(std::move(example));
        }

        if (input.bad())
        {
            throw std::runtime_error(
                "Error while reading SFT dataset: " + path.string()
            );
        }

        if (examples.empty())
        {
            throw std::runtime_error(
                "SFT dataset contains no examples: " + path.string()
            );
        }

        return examples;
    }

    SftSequence encode_sft_example(
        const SftExample& example,
        std::size_t context_length,
        const igris::tokenizer::ByteTokenizer& tokenizer
    )
    {
        if (example.prompt.empty() || example.response.empty())
        {
            throw std::invalid_argument(
                "SFT prompt and response must not be empty."
            );
        }

        if (context_length == 0)
        {
            throw std::invalid_argument(
                "SFT context length must be positive."
            );
        }

        std::string text = example.prompt;
        text += example.response;

        auto tokens = tokenizer.encode(
            text,
            igris::tokenizer::EncodeOptions{
                .add_bos = true,
                .add_eos = true
            }
        );

        if (tokens.size() < 2)
        {
            throw std::runtime_error(
                "Encoded SFT example is too short."
            );
        }

        const std::size_t rows = tokens.size() - 1;

        if (rows > context_length)
        {
            throw std::runtime_error(
                "SFT example exceeds the model context: " +
                std::to_string(rows) + " > " +
                std::to_string(context_length)
            );
        }

        // Position zero is BOS. The first response byte follows the
        // prompt bytes, so target position 1 + prompt.size() begins loss.
        const std::size_t first_response_target =
            1 + example.prompt.size();

        SftSequence sequence;
        sequence.input.assign(tokens.begin(), tokens.end() - 1);
        sequence.targets.assign(tokens.begin() + 1, tokens.end());
        sequence.supervised.resize(rows, 0);

        for (std::size_t row = 0; row < rows; ++row)
        {
            const std::size_t target_position = row + 1;

            if (target_position >= first_response_target)
            {
                sequence.supervised[row] = 1;
            }
        }

        return sequence;
    }

    SftLossGradient masked_cross_entropy(
        std::span<const float> logits,
        std::size_t rows,
        std::size_t vocabulary,
        std::span<const igris::tokenizer::TokenId> targets,
        std::span<const std::uint8_t> supervised
    )
    {
        if (rows == 0 ||
            vocabulary == 0 ||
            logits.size() != rows * vocabulary ||
            targets.size() != rows ||
            supervised.size() != rows)
        {
            throw std::invalid_argument(
                "Invalid masked cross-entropy dimensions."
            );
        }

        std::size_t supervised_count = 0;

        for (std::size_t row = 0; row < rows; ++row)
        {
            if (supervised[row] != 0)
            {
                ++supervised_count;
            }

            if (targets[row] >= vocabulary)
            {
                throw std::out_of_range(
                    "SFT target exceeds the model vocabulary."
                );
            }
        }

        if (supervised_count == 0)
        {
            throw std::invalid_argument(
                "SFT example has no supervised response tokens."
            );
        }

        SftLossGradient result;
        result.gradient.assign(logits.size(), 0.0f);

        double total_loss = 0.0;

        for (std::size_t row = 0; row < rows; ++row)
        {
            if (supervised[row] == 0)
            {
                continue;
            }

            const std::size_t offset = row * vocabulary;
            float maximum = logits[offset];

            for (std::size_t id = 0; id < vocabulary; ++id)
            {
                const float value = logits[offset + id];

                if (!std::isfinite(value))
                {
                    throw std::runtime_error(
                        "SFT logits contain a non-finite value."
                    );
                }

                maximum = std::max(maximum, value);
            }

            double denominator = 0.0;

            for (std::size_t id = 0; id < vocabulary; ++id)
            {
                denominator += std::exp(
                    static_cast<double>(logits[offset + id]) -
                    maximum
                );
            }

            total_loss +=
                std::log(denominator) +
                maximum -
                logits[offset + targets[row]];

            for (std::size_t id = 0; id < vocabulary; ++id)
            {
                const double probability =
                    std::exp(
                        static_cast<double>(logits[offset + id]) -
                        maximum
                    ) / denominator;

                const double expected =
                    id == targets[row] ? 1.0 : 0.0;

                result.gradient[offset + id] =
                    static_cast<float>(
                        (probability - expected) /
                        static_cast<double>(supervised_count)
                    );
            }
        }

        result.loss =
            total_loss / static_cast<double>(supervised_count);

        if (!std::isfinite(result.loss))
        {
            throw std::runtime_error(
                "SFT loss is non-finite."
            );
        }

        return result;
    }
}