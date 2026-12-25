#include "data/iris.hpp"

#include "engine/tensor/tensor.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <istream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace igris::data {

using igris::engine::Tensor;
using igris::training::Dataset;

namespace {

struct IrisRow {
    std::array<float, 4> features{};
    std::size_t label = 0;
};

std::string_view trim(std::string_view text) {
    constexpr std::string_view whitespace =
        " \t\r\n";

    const auto first =
        text.find_first_not_of(whitespace);

    if (first == std::string_view::npos) {
        return {};
    }

    const auto last =
        text.find_last_not_of(whitespace);

    return text.substr(
        first,
        last - first + 1
    );
}

float parse_feature(
    std::string_view text
) {
    text = trim(text);

    float value = 0.0f;

    const char* begin = text.data();
    const char* end = begin + text.size();

    const auto result = std::from_chars(
        begin,
        end,
        value
    );

    if (result.ec != std::errc{} ||
        result.ptr != end ||
        !std::isfinite(value) ||
        value <= 0.0f) {

        throw std::runtime_error(
            "Invalid Iris measurement."
        );
    }

    return value;
}

IrisRow parse_row(
    std::string_view line
) {
    std::array<std::string_view, 5> fields{};

    for (std::size_t i = 0; i < 4; ++i) {
        const auto comma = line.find(',');

        if (comma == std::string_view::npos) {
            throw std::runtime_error(
                "Iris row must contain five fields."
            );
        }

        fields[i] = trim(line.substr(0, comma));

        line.remove_prefix(comma + 1);
    }

    fields[4] = trim(line);

    if (fields[4].find(',') !=
        std::string_view::npos) {
        throw std::runtime_error(
            "Iris row contains extra fields."
        );
    }

    IrisRow row;

    for (std::size_t i = 0; i < 4; ++i) {
        row.features[i] =
            parse_feature(fields[i]);
    }

    bool found = false;

    for (std::size_t i = 0;
         i < iris_labels.size();
         ++i) {

        if (fields[4] == iris_labels[i]) {
            row.label = i;
            found = true;
            break;
        }
    }

    if (!found) {
        throw std::runtime_error(
            "Unknown Iris species."
        );
    }

    return row;
}

void add_row(
    Dataset& dataset,
    const IrisRow& row
) {
    Tensor input({1, 4});

    // Fixed scaling converts centimetres into
    // smaller input values.
    for (std::size_t i = 0; i < 4; ++i) {
        input[i] =
            row.features[i] / 10.0f;
    }

    // One-hot target.
    Tensor target({1, 3}, 0.0f);

    target[row.label] = 1.0f;

    dataset.add(input, target);
}

}

IrisSplit load_iris(
    std::istream& input,
    unsigned int seed
) {
    std::array<std::vector<IrisRow>, 3> groups;

    std::string line;
    std::size_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;

        const std::string_view cleaned =
            trim(line);

        if (cleaned.empty()) {
            continue;
        }

        try {
            IrisRow row = parse_row(cleaned);

            groups[row.label].push_back(row);
        } catch (const std::runtime_error& error) {
            throw std::runtime_error(
                "Iris line " +
                std::to_string(line_number) +
                ": " + error.what()
            );
        }
    }

    if (input.bad()) {
        throw std::runtime_error(
            "Failed to read Iris dataset."
        );
    }

    IrisSplit split;

    std::mt19937 generator(seed);

    for (auto& group : groups) {

        if (group.size() < 3) {
            throw std::runtime_error(
                "Each Iris species requires at least "
                "three samples."
            );
        }

        std::shuffle(
            group.begin(),
            group.end(),
            generator
        );

        // Approximately 70% training.
        // Divide the remainder between validation
        // and testing.
        const std::size_t training_count =
            group.size() * 7 / 10;

        const std::size_t validation_count =
            (group.size() - training_count) / 2;

        const std::size_t validation_end =
            training_count + validation_count;

        for (std::size_t i = 0;
             i < group.size();
             ++i) {

            if (i < training_count) {
                add_row(split.training, group[i]);

            } else if (i < validation_end) {
                add_row(split.validation, group[i]);

            } else {
                add_row(split.test, group[i]);
            }
        }
    }

    return split;
}

}