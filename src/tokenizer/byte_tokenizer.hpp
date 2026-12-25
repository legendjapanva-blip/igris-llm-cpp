#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace igris::tokenizer {

using TokenId = std::uint32_t;

struct EncodeOptions {
    bool add_bos = false;
    bool add_eos = false;
};

enum class SpecialTokenPolicy {
    Skip,
    Reject
};

class ByteTokenizer {
public:
    static constexpr TokenId PAD = 0;
    static constexpr TokenId BOS = 1;
    static constexpr TokenId EOS = 2;

    static constexpr TokenId BYTE_OFFSET = 3;

    static constexpr std::size_t VOCAB_SIZE = 259;

    std::vector<TokenId> encode(
        std::string_view text,
        const EncodeOptions& options = {}
    ) const;

    std::string decode(
        std::span<const TokenId> tokens,
        SpecialTokenPolicy policy =
            SpecialTokenPolicy::Skip
    ) const;

    static constexpr std::size_t vocabulary_size() {
        return VOCAB_SIZE;
    }

    static constexpr bool is_special(TokenId id) {
        return id < BYTE_OFFSET;
    }
};

}