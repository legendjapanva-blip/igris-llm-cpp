#include "tokenizer/byte_tokenizer.hpp"

#include <bit>
#include <climits>
#include <stdexcept>

namespace igris::tokenizer {

static_assert(
    CHAR_BIT == 8,
    "ByteTokenizer requires 8-bit bytes."
);

std::vector<TokenId> ByteTokenizer::encode(
    std::string_view text,
    const EncodeOptions& options
) const {
    std::vector<TokenId> tokens;

    const std::size_t special_count =
        static_cast<std::size_t>(options.add_bos) +
        static_cast<std::size_t>(options.add_eos);

    if (text.size() > tokens.max_size() - special_count) {
        throw std::length_error(
            "Encoded sequence is too large."
        );
    }

    tokens.reserve(text.size() + special_count);

    if (options.add_bos) {
        tokens.push_back(BOS);
    }

    for (const char character : text) {
        const auto byte =
            static_cast<unsigned char>(character);

        tokens.push_back(
            BYTE_OFFSET + static_cast<TokenId>(byte)
        );
    }

    if (options.add_eos) {
        tokens.push_back(EOS);
    }

    return tokens;
}

std::string ByteTokenizer::decode(
    std::span<const TokenId> tokens,
    SpecialTokenPolicy policy
) const {
    if (policy != SpecialTokenPolicy::Skip &&
        policy != SpecialTokenPolicy::Reject) {
        throw std::invalid_argument(
            "Invalid special token policy."
        );
    }

    std::string text;
    text.reserve(tokens.size());

    for (const TokenId id : tokens) {
        if (id >= VOCAB_SIZE) {
            throw std::out_of_range(
                "Token ID is outside the vocabulary."
            );
        }

        if (is_special(id)) {
            if (policy == SpecialTokenPolicy::Reject) {
                throw std::invalid_argument(
                    "Special token encountered during decoding."
                );
            }

            continue;
        }

        const auto byte = static_cast<unsigned char>(
            id - BYTE_OFFSET
        );

        text.push_back(
            std::bit_cast<char>(byte)
        );
    }

    return text;
}

}