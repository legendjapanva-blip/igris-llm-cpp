#include "test_utils.hpp"

#include "model/sequential.hpp"
#include "training/dataset.hpp"
#include "training/training_config.hpp"

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

using igris::engine::Tensor;
using igris::model::Sequential;
using namespace igris::training;

bool run_training_config_tests() {
    TestSuite suite;

    std::cout << "\n===== TRAINING CONFIG TESTS =====\n";

    TrainingConfig config;

    suite.check(config.epochs == 100, "Default epochs");
    suite.check(config.batch_size == 16, "Default batch size");
    suite.check(config.seed == 42, "Default seed");

    validate_training_config(config);
    suite.check(true, "Default configuration is valid");

    TrainingConfig invalid = config;

    invalid.epochs = 0;
    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject zero epochs"
    );

    invalid = config;
    invalid.batch_size = 0;
    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject zero batch size"
    );

    invalid = config;
    invalid.learning_rate = 0.0f;
    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject zero learning rate"
    );

    invalid.learning_rate =
        std::numeric_limits<float>::infinity();

    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject infinite learning rate"
    );

    invalid.learning_rate =
        std::numeric_limits<float>::quiet_NaN();

    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject NaN learning rate"
    );

    invalid = config;
    invalid.early_stopping.patience = 0;

    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject zero patience"
    );

    invalid = config;
    invalid.early_stopping.min_delta = -0.1;

    suite.check_throws<std::invalid_argument>(
        [&] { validate_training_config(invalid); },
        "Reject negative minimum improvement"
    );

    config.epochs = 25;
    config.batch_size = 2;
    config.learning_rate = 0.05f;
    config.seed = 123;
    config.early_stopping.patience = 4;
    config.early_stopping.min_delta = 0.0001;
    config.early_stopping.restore_best = false;

    std::stringstream stream;
    save_training_config(stream, config);

    const TrainingConfig loaded =
        load_training_config(stream);

    suite.check(
        loaded.epochs == config.epochs &&
        loaded.batch_size == config.batch_size &&
        loaded.learning_rate == config.learning_rate &&
        loaded.shuffle == config.shuffle &&
        loaded.seed == config.seed &&
        loaded.early_stopping.patience ==
            config.early_stopping.patience &&
        loaded.early_stopping.min_delta ==
            config.early_stopping.min_delta &&
        loaded.early_stopping.restore_best ==
            config.early_stopping.restore_best,
        "Configuration serialization round trip"
    );

    std::stringstream bad_header("INVALID_CONFIG\n");

    suite.check_throws<std::runtime_error>(
        [&] { load_training_config(bad_header); },
        "Reject invalid header"
    );

    std::stringstream incomplete(
        "IGRIS_N1_TRAINING_CONFIG_V1\n"
        "epochs 10\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] { load_training_config(incomplete); },
        "Reject incomplete configuration"
    );

    std::stringstream negative(
        "IGRIS_N1_TRAINING_CONFIG_V1\n"
        "epochs -1\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] { load_training_config(negative); },
        "Reject negative epoch count"
    );

    std::stringstream trailing;
    save_training_config(trailing, config);
    trailing << "unexpected\n";

    suite.check_throws<std::runtime_error>(
        [&] { load_training_config(trailing); },
        "Reject trailing data"
    );

    Dataset training_data;

    for (int i = 1; i <= 4; ++i) {
        training_data.add(
            Tensor({1, 1}, static_cast<float>(i)),
            Tensor({1, 1}, static_cast<float>(i * 2))
        );
    }

    Dataset validation_data;

    validation_data.add(
        Tensor({1, 1}, 1.5f),
        Tensor({1, 1}, 3.0f)
    );

    Sequential first_model;
    Sequential second_model;

    first_model.add_linear(1, 1, config.seed);
    second_model.add_linear(1, 1, config.seed);

    const TrainingReport first_report =
        train_configured(
            first_model, training_data,
            validation_data, config
        );

    const TrainingReport second_report =
        train_configured(
            second_model, training_data,
            validation_data, config
        );

    suite.check(
        !first_report.epochs.empty(),
        "Configured training produces epochs"
    );

    bool matching =
        first_report.epochs.size() ==
        second_report.epochs.size();

    for (std::size_t i = 0;
         matching && i < first_report.epochs.size();
         ++i) {

        const auto& a = first_report.epochs[i];
        const auto& b = second_report.epochs[i];

        matching =
            std::isfinite(a.training_loss) &&
            a.training_loss == b.training_loss &&
            a.validation.mean_squared_error_sum ==
                b.validation.mean_squared_error_sum &&
            a.improved == b.improved;
    }

    suite.check(matching, "Seeded histories match");

    const auto first = capture_checkpoint(first_model);
    const auto second = capture_checkpoint(second_model);

    bool same_parameters =
        first.parameters.size() == second.parameters.size();

    for (std::size_t i = 0;
         same_parameters && i < first.parameters.size();
         ++i) {

        const Tensor& a = first.parameters[i];
        const Tensor& b = second.parameters[i];

        if (a.shape() != b.shape()) {
            same_parameters = false;
            break;
        }

        for (std::size_t j = 0; j < a.size(); ++j) {
            if (a[j] != b[j]) {
                same_parameters = false;
                break;
            }
        }
    }

    suite.check(same_parameters, "Seeded parameters match");

    Dataset empty;

    suite.check_throws<std::invalid_argument>(
        [&] {
            train_configured(
                first_model, empty,
                validation_data, config
            );
        },
        "Reject empty training data"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            train_configured(
                first_model, training_data,
                empty, config
            );
        },
        "Reject empty validation data"
    );

    suite.summary();
    return suite.passed();
}