#include "tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <istream>
#include <locale>
#include <map>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace igris::tokenizer {

namespace {

using Pair = std::pair<TokenId, TokenId>;

std::string read_token(std::istream& input) {
    std::string token;

    if (!(input >> token)) {
        throw std::runtime_error(
            "Incomplete BPE vocabulary."
        );
    }

    return token;
}

std::size_t read_size(std::istream& input) {
    const std::string token = read_token(input);

    std::size_t value = 0;

    const char* begin = token.data();
    const char* end = begin + token.size();

    const auto result =
        std::from_chars(begin, end, value);

    if (result.ec != std::errc{} ||
        result.ptr != end) {
        throw std::runtime_error(
            "Invalid BPE numeric value."
        );
    }

    return value;
}

}

BpeTokenizer::BpeTokenizer()
    : token_lengths_(
          ByteTokenizer::VOCAB_SIZE,
          1
      ) {
    token_lengths_[ByteTokenizer::PAD] = 0;
    token_lengths_[ByteTokenizer::BOS] = 0;
    token_lengths_[ByteTokenizer::EOS] = 0;
}

std::size_t BpeTokenizer::vocabulary_size() const {
    return token_lengths_.size();
}

const std::vector<BpeMerge>&
BpeTokenizer::merges() const {
    return merges_;
}

void BpeTokenizer::add_merge(
    const BpeMerge& merge
) {
    if (merges_.size() >= MAX_MERGES) {
        throw std::length_error(
            "BPE merge limit exceeded."
        );
    }

    // A merge may reference only existing byte tokens
    // or earlier merged tokens.
    if (ByteTokenizer::is_special(merge.left) ||
        ByteTokenizer::is_special(merge.right) ||
        merge.left >= vocabulary_size() ||
        merge.right >= vocabulary_size()) {
        throw std::runtime_error(
            "Invalid BPE merge token ID."
        );
    }

    const std::size_t left_length =
        token_lengths_[merge.left];

    const std::size_t right_length =
        token_lengths_[merge.right];

    if (right_length > MAX_TOKEN_BYTES ||
        left_length > MAX_TOKEN_BYTES - right_length) {
        throw std::runtime_error(
            "BPE token exceeds maximum byte length."
        );
    }

    merges_.push_back(merge);

    token_lengths_.push_back(
        left_length + right_length
    );
}

void BpeTokenizer::apply_merge(
    std::vector<TokenId>& tokens,
    const BpeMerge& merge,
    TokenId replacement
) {
    std::size_t read = 0;
    std::size_t write = 0;

    // Replace matching pairs from left to right.
    // Overlapping pairs are not replaced twice.
    while (read < tokens.size()) {
        if (read + 1 < tokens.size() &&
            tokens[read] == merge.left &&
            tokens[read + 1] == merge.right) {

            tokens[write++] = replacement;
            read += 2;

        } else {
            tokens[write++] = tokens[read++];
        }
    }

    tokens.resize(write);
}

BpeTokenizer BpeTokenizer::train(
    std::span<const std::string> documents,
    std::size_t target_vocab_size,
    std::size_t min_frequency
) {
    if (documents.empty()) {
        throw std::invalid_argument(
            "BPE training requires documents."
        );
    }

    if (target_vocab_size < ByteTokenizer::VOCAB_SIZE ||
        target_vocab_size - ByteTokenizer::VOCAB_SIZE >
            MAX_MERGES) {
        throw std::invalid_argument(
            "Invalid target vocabulary size."
        );
    }

    if (min_frequency == 0) {
        throw std::invalid_argument(
            "Minimum frequency must be positive."
        );
    }

    ByteTokenizer byte_tokenizer;
    BpeTokenizer result;

    std::vector<std::vector<TokenId>> sequences;
    sequences.reserve(documents.size());

    for (const std::string& document : documents) {
        sequences.push_back(
            byte_tokenizer.encode(document)
        );
    }

    while (result.vocabulary_size() < target_vocab_size) {

        // Ordered map makes equal-frequency choices
        // deterministic.
        std::map<Pair, std::size_t> frequencies;

        for (const auto& sequence : sequences) {
            for (std::size_t i = 1;
                 i < sequence.size();
                 ++i) {

                const TokenId left = sequence[i - 1];
                const TokenId right = sequence[i];

                const std::size_t left_length =
                    result.token_lengths_[left];

                const std::size_t right_length =
                    result.token_lengths_[right];

                if (left_length >
                    MAX_TOKEN_BYTES - right_length) {
                    continue;
                }

                ++frequencies[{left, right}];
            }
        }

        Pair best_pair{};
        std::size_t best_frequency = 0;

        for (const auto& entry : frequencies) {
            if (entry.second > best_frequency) {
                best_pair = entry.first;
                best_frequency = entry.second;
            }
        }

        if (best_frequency < min_frequency) {
            break;
        }

        const TokenId new_id =
            static_cast<TokenId>(
                result.vocabulary_size()
            );

        const BpeMerge merge{
            best_pair.first,
            best_pair.second
        };

        result.add_merge(merge);

        for (auto& sequence : sequences) {
            apply_merge(
                sequence,
                merge,
                new_id
            );
        }
    }

    return result;
}

std::vector<TokenId> BpeTokenizer::encode(
    std::string_view text,
    const EncodeOptions& options
) const {
    ByteTokenizer byte_tokenizer;

    std::vector<TokenId> tokens =
        byte_tokenizer.encode(text);

    // Apply merges in their learned order.
    for (std::size_t i = 0;
         i < merges_.size();
         ++i) {

        const TokenId new_id =
            static_cast<TokenId>(
                ByteTokenizer::VOCAB_SIZE + i
            );

        apply_merge(
            tokens,
            merges_[i],
            new_id
        );
    }

    if (options.add_bos) {
        tokens.insert(
            tokens.begin(),
            ByteTokenizer::BOS
        );
    }

    if (options.add_eos) {
        tokens.push_back(ByteTokenizer::EOS);
    }

    return tokens;
}

std::string BpeTokenizer::decode(
    std::span<const TokenId> tokens,
    SpecialTokenPolicy policy,
    std::size_t max_output_bytes
) const {
    if (policy != SpecialTokenPolicy::Skip &&
        policy != SpecialTokenPolicy::Reject) {
        throw std::invalid_argument(
            "Invalid special token policy."
        );
    }

    std::size_t output_length = 0;

    // Validate IDs and calculate the expanded size.
    for (const TokenId id : tokens) {
        if (id >= vocabulary_size()) {
            throw std::out_of_range(
                "BPE token ID is outside the vocabulary."
            );
        }

        if (ByteTokenizer::is_special(id)) {
            if (policy == SpecialTokenPolicy::Reject) {
                throw std::invalid_argument(
                    "Special token encountered."
                );
            }

            continue;
        }

        const std::size_t length =
            token_lengths_[id];

        if (length > max_output_bytes - output_length) {
            throw std::length_error(
                "Decoded text exceeds the output limit."
            );
        }

        output_length += length;
    }

    std::string output;
    output.reserve(output_length);

    std::vector<TokenId> stack;

    for (const TokenId id : tokens) {
        if (ByteTokenizer::is_special(id)) {
            continue;
        }

        stack.push_back(id);

        // Expand merged tokens without recursive calls.
        while (!stack.empty()) {
            const TokenId current = stack.back();
            stack.pop_back();

            if (current < ByteTokenizer::VOCAB_SIZE) {
                const auto byte =
                    static_cast<unsigned char>(
                        current - ByteTokenizer::BYTE_OFFSET
                    );

                output.push_back(
                    std::bit_cast<char>(byte)
                );

            } else {
                const std::size_t index =
                    current - ByteTokenizer::VOCAB_SIZE;

                const BpeMerge& merge =
                    merges_.at(index);

                // Stack order preserves left-to-right text.
                stack.push_back(merge.right);
                stack.push_back(merge.left);
            }
        }
    }

    return output;
}

void BpeTokenizer::save(
    std::ostream& output
) const {
    std::ostringstream buffer;
    buffer.imbue(std::locale::classic());

    buffer << "IGRIS_N1_BPE_V1\n"
           << merges_.size() << '\n';

    for (const BpeMerge& merge : merges_) {
        buffer << merge.left << ' '
               << merge.right << '\n';
    }

    if (!buffer) {
        throw std::runtime_error(
            "Failed to format BPE vocabulary."
        );
    }

    output << buffer.str();

    if (!output) {
        throw std::runtime_error(
            "Failed to save BPE vocabulary."
        );
    }
}

BpeTokenizer BpeTokenizer::load(
    std::istream& input
) {
    if (read_token(input) != "IGRIS_N1_BPE_V1") {
        throw std::runtime_error(
            "Invalid BPE vocabulary header."
        );
    }

    const std::size_t count =
        read_size(input);

    if (count > MAX_MERGES) {
        throw std::runtime_error(
            "BPE vocabulary exceeds the merge limit."
        );
    }

    BpeTokenizer result;

    std::set<Pair> seen;

    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t left = read_size(input);
        const std::size_t right = read_size(input);

        // Check before converting to TokenId.
        if (left >= result.vocabulary_size() ||
            right >= result.vocabulary_size()) {
            throw std::runtime_error(
                "BPE merge references an unknown token."
            );
        }

        const Pair pair{
            static_cast<TokenId>(left),
            static_cast<TokenId>(right)
        };

        if (!seen.insert(pair).second) {
            throw std::runtime_error(
                "Duplicate BPE merge."
            );
        }

        result.add_merge({
            pair.first,
            pair.second
        });
    }

    std::string extra;

    if (input >> extra) {
        throw std::runtime_error(
            "Unexpected trailing BPE data."
        );
    }

    if (input.bad()) {
        throw std::runtime_error(
            "Failed to read BPE vocabulary."
        );
    }

    return result;
}

}