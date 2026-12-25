#pragma once

#include "training/dataset.hpp"

#include <array>
#include <iosfwd>
#include <string_view>

namespace igris::data {

inline constexpr std::array<std::string_view, 3>
    iris_labels = {
        "Iris-setosa",
        "Iris-versicolor",
        "Iris-virginica"
    };

struct IrisSplit {
    igris::training::Dataset training;
    igris::training::Dataset validation;
    igris::training::Dataset test;
};

// Read the UCI Iris data format.
//
// Each row contains four measurements and a species.
//
// Samples are shuffled within each species before
// being divided into training, validation and test sets.
IrisSplit load_iris(
    std::istream& input,
    unsigned int seed = 42
);

}