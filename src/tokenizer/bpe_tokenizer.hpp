#pragma once

#include "tokenizer/byte_tokenizer.hpp"

#include <cstddef>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace igris::tokenizer {

struct BpeMerge {
    TokenId left = 0;
    TokenId right = 0;

    bool operator==(const BpeMerge&) const = default;
};

class BpeTokenizer {
public:
    static constexpr std::size_t MAX_MERGES = 100000;

    // Maximum expanded byte length of one vocabulary token.
    static constexpr std::size_t MAX_TOKEN_BYTES =
        1024 * 1024;

    BpeTokenizer();

    // Learn merges from separate documents.
    //
    // target_vocab_size includes the 259 base tokens.
    static BpeTokenizer train(
        std::span<const std::string> documents,
        std::size_t target_vocab_size,
        std::size_t min_frequency = 2
    );

    std::vector<TokenId> encode(
        std::string_view text,
        const EncodeOptions& options = {}
    ) const;

    std::string decode(
        std::span<const TokenId> tokens,
        SpecialTokenPolicy policy =
            SpecialTokenPolicy::Skip,
        std::size_t max_output_bytes =
            64 * 1024 * 1024
    ) const;

    std::size_t vocabulary_size() const;

    const std::vector<BpeMerge>& merges() const;

    void save(std::ostream& output) const;

    static BpeTokenizer load(std::istream& input);

private:
    std::vector<BpeMerge> merges_;

    // Expanded byte length for each token.
    std::vector<std::size_t> token_lengths_;

    void add_merge(const BpeMerge& merge);

    static void apply_merge(
        std::vector<TokenId>& tokens,
        const BpeMerge& merge,
        TokenId replacement
    );
};

}