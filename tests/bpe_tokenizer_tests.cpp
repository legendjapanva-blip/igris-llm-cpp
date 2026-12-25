#include "test_utils.hpp"

#include "tokenizer/bpe_tokenizer.hpp"

#include <bit>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using igris::tokenizer::BpeTokenizer;
using igris::tokenizer::ByteTokenizer;
using igris::tokenizer::EncodeOptions;
using igris::tokenizer::SpecialTokenPolicy;
using igris::tokenizer::TokenId;

bool run_bpe_tokenizer_tests() {
    TestSuite suite;

    std::cout
        << "\n===== BPE TOKENIZER TESTS =====\n";

    // Test 1: Untrained tokenizer.
    BpeTokenizer base;

    suite.check(
        base.vocabulary_size() == 259,
        "Base vocabulary contains 259 tokens"
    );

    suite.check(
        base.encode("Hi") ==
            std::vector<TokenId>{75, 108},
        "Untrained BPE uses byte IDs"
    );

    // Test 2: Learn predictable merges.
    const std::vector<std::string> corpus = {
        "abab",
        "abab"
    };

    BpeTokenizer tokenizer =
        BpeTokenizer::train(corpus, 261, 2);

    suite.check(
        tokenizer.vocabulary_size() == 261,
        "Training learns two merges"
    );

    suite.check(
        tokenizer.merges().size() == 2,
        "Merge count is correct"
    );

    const auto encoded = tokenizer.encode("abab");

    suite.check(
        encoded == std::vector<TokenId>{260},
        "Repeated sequence becomes one token"
    );

    suite.check(
        tokenizer.decode(encoded) == "abab",
        "Merged token decodes correctly"
    );

    // Test 3: Deterministic training.
    BpeTokenizer second =
        BpeTokenizer::train(corpus, 261, 2);

    suite.check(
        tokenizer.merges() == second.merges(),
        "Repeated training learns identical merges"
    );

    // Test 4: Special tokens.
    EncodeOptions options;
    options.add_bos = true;
    options.add_eos = true;

    const auto marked =
        tokenizer.encode("abab", options);

    suite.check(
        marked == std::vector<TokenId>{1, 260, 2},
        "BOS and EOS surround merged tokens"
    );

    suite.check(
        tokenizer.decode(marked) == "abab",
        "Decoding skips special tokens"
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

    // Test 5: Unseen bytes and UTF-8.
    const std::string utf8 =
        "New text \xE2\x82\xAC "
        "\xE4\xB8\x96\xE7\x95\x8C";

    suite.check(
        tokenizer.decode(
            tokenizer.encode(utf8)
        ) == utf8,
        "Unseen UTF-8 bytes round trip"
    );

    std::string all_bytes;

    for (unsigned int i = 0; i < 256; ++i) {
        all_bytes.push_back(
            std::bit_cast<char>(
                static_cast<unsigned char>(i)
            )
        );
    }

    suite.check(
        tokenizer.decode(
            tokenizer.encode(all_bytes)
        ) == all_bytes,
        "All 256 byte values round trip"
    );

    // Test 6: Save and reload vocabulary.
    std::stringstream saved;

    tokenizer.save(saved);

    BpeTokenizer loaded =
        BpeTokenizer::load(saved);

    suite.check(
        loaded.merges() == tokenizer.merges(),
        "Saved merge rules are restored"
    );

    suite.check(
        loaded.encode("abab") == encoded,
        "Reloaded vocabulary encodes identically"
    );

    suite.check(
        loaded.decode(encoded) == "abab",
        "Reloaded vocabulary decodes correctly"
    );

    // Test 7: Overlapping pairs.
    const std::vector<std::string> repeated = {
        "aaaaa"
    };

    BpeTokenizer overlap =
        BpeTokenizer::train(repeated, 260, 2);

    const auto overlap_tokens =
        overlap.encode("aaaaa");

    suite.check(
        overlap_tokens.size() == 3,
        "Overlapping pairs merge left to right"
    );

    suite.check(
        overlap.decode(overlap_tokens) == "aaaaa",
        "Overlapping pair input round trips"
    );

    // Test 8: Document boundaries.
    const std::vector<std::string> separate = {
        "a", "b", "a", "b"
    };

    BpeTokenizer boundaries =
        BpeTokenizer::train(separate, 260, 2);

    suite.check(
        boundaries.vocabulary_size() == 259,
        "Training preserves document boundaries"
    );

    // Test 9: Invalid settings.
    suite.check_throws<std::invalid_argument>(
        [&] {
            BpeTokenizer::train(corpus, 258);
        },
        "Reject vocabulary smaller than base"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            BpeTokenizer::train(corpus, 260, 0);
        },
        "Reject zero minimum frequency"
    );

    const std::vector<std::string> empty_corpus;

    suite.check_throws<std::invalid_argument>(
        [&] {
            BpeTokenizer::train(empty_corpus, 260);
        },
        "Reject empty training corpus"
    );

    // Test 10: Invalid token IDs and output limits.
    const std::vector<TokenId> invalid = {
        999999
    };

    suite.check_throws<std::out_of_range>(
        [&] {
            tokenizer.decode(invalid);
        },
        "Reject unknown token IDs"
    );

    suite.check_throws<std::length_error>(
        [&] {
            tokenizer.decode(
                encoded,
                SpecialTokenPolicy::Skip,
                3
            );
        },
        "Reject output exceeding byte limit"
    );

    // Test 11: Invalid vocabulary files.
    std::stringstream bad_header(
        "INVALID_BPE\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            BpeTokenizer::load(bad_header);
        },
        "Reject invalid vocabulary header"
    );

    std::stringstream forward_reference(
        "IGRIS_N1_BPE_V1\n"
        "1\n"
        "259 100\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            BpeTokenizer::load(forward_reference);
        },
        "Reject forward token references"
    );

    std::stringstream special_merge(
        "IGRIS_N1_BPE_V1\n"
        "1\n"
        "0 100\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            BpeTokenizer::load(special_merge);
        },
        "Reject merges containing special tokens"
    );

    std::stringstream duplicate(
        "IGRIS_N1_BPE_V1\n"
        "2\n"
        "100 101\n"
        "100 101\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            BpeTokenizer::load(duplicate);
        },
        "Reject duplicate merges"
    );

    suite.summary();
    return suite.passed();
}