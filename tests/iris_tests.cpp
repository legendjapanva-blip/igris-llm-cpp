#include "test_utils.hpp"
#include "data/iris.hpp"

#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <vector>

bool run_iris_tests() {
    TestSuite suite;

    std::cout << "\n===== IRIS DATASET TESTS =====\n";

    // Synthetic records for testing the loader.
    std::stringstream fixture;

    for (const auto label : igris::data::iris_labels) {
        for (int i = 0; i < 6; ++i) {
            fixture << "5.0,3.0,1.5,0.2," << label << '\n';
        }
    }

    const auto split = igris::data::load_iris(fixture, 42);

    suite.check(split.training.size() == 12, "Training split size");
    suite.check(split.validation.size() == 3, "Validation split size");
    suite.check(split.test.size() == 3, "Test split size");

    const auto& sample = split.training.at(0);

    suite.check(
        sample.input.shape() == std::vector<std::size_t>{1, 4},
        "Input has four features"
    );

    suite.check(
        sample.target.shape() == std::vector<std::size_t>{1, 3},
        "Target has three classes"
    );

    suite.check(
        std::abs(sample.input[0] - 0.5f) < 0.000001f,
        "Measurements are scaled"
    );

    suite.check(
        sample.target.sum() == 1.0f,
        "Target is one-hot"
    );

    bool balanced = true;

    for (std::size_t label = 0; label < 3; ++label) {
        std::size_t train = 0;
        std::size_t validation = 0;
        std::size_t test = 0;

        for (std::size_t i = 0; i < split.training.size(); ++i) {
            if (split.training.at(i).target[label] == 1.0f) {
                ++train;
            }
        }

        for (std::size_t i = 0; i < split.validation.size(); ++i) {
            if (split.validation.at(i).target[label] == 1.0f) {
                ++validation;
            }
        }

        for (std::size_t i = 0; i < split.test.size(); ++i) {
            if (split.test.at(i).target[label] == 1.0f) {
                ++test;
            }
        }

        if (train != 4 || validation != 1 || test != 1) {
            balanced = false;
        }
    }

    suite.check(balanced, "Every split contains all species");

    std::stringstream invalid_number(
        "abc,3.0,1.5,0.2,Iris-setosa\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] { igris::data::load_iris(invalid_number); },
        "Reject invalid measurement"
    );

    std::stringstream invalid_label(
        "5.0,3.0,1.5,0.2,Unknown\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] { igris::data::load_iris(invalid_label); },
        "Reject unknown species"
    );

    std::stringstream missing_field("5.0,3.0,Iris-setosa\n");

    suite.check_throws<std::runtime_error>(
        [&] { igris::data::load_iris(missing_field); },
        "Reject incomplete rows"
    );

    std::stringstream empty;

    suite.check_throws<std::runtime_error>(
        [&] { igris::data::load_iris(empty); },
        "Reject empty dataset"
    );

    std::stringstream insufficient(
        "5.0,3.0,1.5,0.2,Iris-setosa\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] { igris::data::load_iris(insufficient); },
        "Reject insufficient species samples"
    );

    suite.summary();
    return suite.passed();
}