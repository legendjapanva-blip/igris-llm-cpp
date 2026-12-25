#include "test_utils.hpp"

#include "tokenizer/byte_tokenizer.hpp"

#include <bit>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

using igris::tokenizer::ByteTokenizer;
using igris::tokenizer::EncodeOptions;
using igris::tokenizer::SpecialTokenPolicy;
using igris::tokenizer::TokenId;

bool run_byte_tokenizer_tests() {
    TestSuite suite;

    std::cout
        << "\n===== BYTE TOKENIZER TESTS =====\n";

    ByteTokenizer tokenizer;

    suite.check(
        tokenizer.vocabulary_size() == 259,
        "Vocabulary contains 259 tokens"
    );

    // Test 1: Known encoding.
    const auto hi = tokenizer.encode("Hi");

    suite.check(
        hi == std::vector<TokenId>{75, 108},
        "ASCII encoding uses byte offset"
    );

    suite.check(
        tokenizer.decode(hi) == "Hi",
        "ASCII decoding restores text"
    );

    // Test 2: Empty input.
    const auto empty = tokenizer.encode("");

    suite.check(
        empty.empty(),
        "Empty text produces no byte tokens"
    );

    suite.check(
        tokenizer.decode(empty).empty(),
        "Empty tokens produce empty text"
    );

    // Test 3: Special tokens.
    EncodeOptions options;
    options.add_bos = true;
    options.add_eos = true;

    const auto marked = tokenizer.encode("Hi", options);

    suite.check(
        marked == std::vector<TokenId>{1, 75, 108, 2},
        "BOS and EOS appear in the correct positions"
    );

    suite.check(
        tokenizer.decode(marked) == "Hi",
        "Decoding skips special tokens by default"
    );

    suite.check(
        tokenizer.encode("", options) ==
            std::vector<TokenId>{1, 2},
        "Empty text supports sequence markers"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            tokenizer.decode(
                marked,
                SpecialTokenPolicy::Reject
            );
        },
        "Strict decoding rejects special tokens"
    );

    // Test 4: Every possible byte.
    std::string all_bytes;

    for (unsigned int i = 0; i < 256; ++i) {
        const auto byte = static_cast<unsigned char>(i);
        all_bytes.push_back(std::bit_cast<char>(byte));
    }

    const auto all_tokens = tokenizer.encode(all_bytes);

    bool correct_ids = all_tokens.size() == 256;

    for (std::size_t i = 0;
         correct_ids && i < all_tokens.size();
         ++i) {
        correct_ids =
            all_tokens[i] ==
            static_cast<TokenId>(i + ByteTokenizer::BYTE_OFFSET);
    }

    suite.check(
        correct_ids,
        "All byte values map to valid IDs"
    );

    suite.check(
        tokenizer.decode(all_tokens) == all_bytes,
        "All 256 byte values round trip"
    );

    // Test 5: UTF-8 text.
    const std::string unicode =
        "Hello \xE2\x82\xAC "
        "\xE4\xB8\x96\xE7\x95\x8C";

    const auto unicode_tokens =
        tokenizer.encode(unicode);

    suite.check(
        tokenizer.decode(unicode_tokens) == unicode,
        "UTF-8 bytes round trip"
    );

    suite.check(
        unicode_tokens.size() == unicode.size(),
        "Each UTF-8 byte produces one token"
    );

    // Test 6: Embedded null byte.
    const std::string binary_text("A\0B", 3);

    suite.check(
        tokenizer.decode(
            tokenizer.encode(binary_text)
        ) == binary_text,
        "Embedded null bytes are preserved"
    );

    // Test 7: Special token handling.
    const std::vector<TokenId> special_only = {
        ByteTokenizer::PAD,
        ByteTokenizer::BOS,
        ByteTokenizer::EOS
    };

    suite.check(
        tokenizer.decode(special_only).empty(),
        "Padding and sequence markers can be skipped"
    );

    // Test 8: Invalid token IDs.
    const std::vector<TokenId> invalid = {
        75, 259
    };

    suite.check_throws<std::out_of_range>(
        [&] {
            tokenizer.decode(invalid);
        },
        "Reject out-of-vocabulary token IDs"
    );

    suite.summary();
    return suite.passed();
}