#include "language/sft_dataset.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }
}

int main()
{
    try
    {
        igris::tokenizer::ByteTokenizer tokenizer;

        const auto sequence =
            igris::language::encode_sft_example(
                {"U:", " A"},
                32,
                tokenizer
            );

        require(
            sequence.input.size() == sequence.targets.size(),
            "Input and target sizes should match."
        );

        require(
            sequence.supervised.size() == sequence.targets.size(),
            "Mask and target sizes should match."
        );

        require(
            sequence.supervised[0] == 0 &&
            sequence.supervised[1] == 0,
            "Prompt targets must be masked."
        );

        require(
            sequence.supervised[2] == 1 &&
            sequence.supervised.back() == 1,
            "Response and EOS targets must be supervised."
        );

        const std::vector<float> logits{
            0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f
        };
        const std::vector<igris::tokenizer::TokenId> targets{2, 1};
        const std::vector<std::uint8_t> mask{0, 1};

        const auto loss =
            igris::language::masked_cross_entropy(
                logits,
                2,
                4,
                targets,
                mask
            );

        require(std::isfinite(loss.loss), "Loss must be finite.");

        for (std::size_t i = 0; i < 4; ++i)
        {
            require(
                loss.gradient[i] == 0.0f,
                "Prompt-row gradients must be zero."
            );
        }

        require(
            std::abs(loss.gradient[5]) > 0.0f,
            "Response-row gradient should be nonzero."
        );

        bool long_example_rejected = false;

        try
        {
            (void)igris::language::encode_sft_example(
                {"long prompt", "long answer"},
                4,
                tokenizer
            );
        }
        catch (const std::runtime_error&)
        {
            long_example_rejected = true;
        }

        require(
            long_example_rejected,
            "Examples longer than context must be rejected."
        );

        std::cout << "SFT dataset tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "SFT dataset test failed: "
                  << error.what() << '\n';
        return 1;
    }
}