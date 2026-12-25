#include "test_utils.hpp"

#include "model/sequential.hpp"

#include "training/dataset.hpp"
#include "training/training_config.hpp"
#include "training/training_intelligence.hpp"
#include "training/training_schedule.hpp"

#include "engine/tensor/tensor.hpp"

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using igris::engine::Tensor;
using igris::model::Sequential;

using namespace igris::training;

bool run_training_schedule_tests() {
    TestSuite suite;

    std::cout
        << "\n===== TRAINING SCHEDULE TESTS =====\n";

    // --------------------------------------------------
    // Test 1: Step schedule
    // --------------------------------------------------

    StepScheduleConfig schedule;

    schedule.step_size = 3;

    schedule.decay_factor = 0.5f;

    schedule.minimum_rate = 0.01f;

    const float initial_rate = 0.1f;

    suite.check(
        std::abs(
            learning_rate_for_epoch(
                initial_rate,
                schedule,
                0
            ) - 0.1f
        ) < 0.000001f,
        "First epoch uses initial learning rate"
    );

    suite.check(
        std::abs(
            learning_rate_for_epoch(
                initial_rate,
                schedule,
                2
            ) - 0.1f
        ) < 0.000001f,
        "Learning rate stays constant within a step"
    );

    suite.check(
        std::abs(
            learning_rate_for_epoch(
                initial_rate,
                schedule,
                3
            ) - 0.05f
        ) < 0.000001f,
        "Learning rate decays after one step"
    );

    suite.check(
        std::abs(
            learning_rate_for_epoch(
                initial_rate,
                schedule,
                6
            ) - 0.025f
        ) < 0.000001f,
        "Learning rate decays after two steps"
    );

    suite.check(
        std::abs(
            learning_rate_for_epoch(
                initial_rate,
                schedule,
                100
            ) - 0.01f
        ) < 0.000001f,
        "Learning rate respects minimum rate"
    );

    // --------------------------------------------------
    // Test 2: Invalid schedule settings
    // --------------------------------------------------

    StepScheduleConfig invalid =
        schedule;

    invalid.step_size = 0;

    suite.check_throws<std::invalid_argument>(
        [&] {
            validate_schedule_config(
                initial_rate,
                invalid
            );
        },
        "Reject zero step size"
    );

    invalid = schedule;

    invalid.decay_factor = 0.0f;

    suite.check_throws<std::invalid_argument>(
        [&] {
            validate_schedule_config(
                initial_rate,
                invalid
            );
        },
        "Reject zero decay factor"
    );

    invalid.decay_factor = 1.5f;

    suite.check_throws<std::invalid_argument>(
        [&] {
            validate_schedule_config(
                initial_rate,
                invalid
            );
        },
        "Reject decay factor above one"
    );

    invalid.decay_factor =
        std::numeric_limits<float>::quiet_NaN();

    suite.check_throws<std::invalid_argument>(
        [&] {
            validate_schedule_config(
                initial_rate,
                invalid
            );
        },
        "Reject NaN decay factor"
    );

    invalid = schedule;

    invalid.minimum_rate = 0.2f;

    suite.check_throws<std::invalid_argument>(
        [&] {
            validate_schedule_config(
                initial_rate,
                invalid
            );
        },
        "Reject minimum rate above initial rate"
    );

    // --------------------------------------------------
    // Test 3: Constant learning rate
    // --------------------------------------------------

    StepScheduleConfig constant_schedule =
        schedule;

    constant_schedule.decay_factor = 1.0f;

    suite.check(
        std::abs(
            learning_rate_for_epoch(
                initial_rate,
                constant_schedule,
                100
            ) - initial_rate
        ) < 0.000001f,
        "Decay factor one keeps learning rate constant"
    );

    // --------------------------------------------------
    // Test 4: Loss statistics
    // --------------------------------------------------

    const std::vector<double> losses = {
        1.0,
        2.0,
        3.0,
        4.0
    };

    const LossStatistics stats =
        summarize_losses(
            losses
        );

    suite.check(
        stats.count == 4,
        "Statistics count is correct"
    );

    suite.check(
        stats.minimum == 1.0,
        "Minimum loss is correct"
    );

    suite.check(
        stats.maximum == 4.0,
        "Maximum loss is correct"
    );

    suite.check(
        std::abs(
            stats.mean - 2.5
        ) < 0.000001,
        "Mean loss is correct"
    );

    // Sample variance for {1, 2, 3, 4}
    // is 5 / 3.
    const double expected_stddev =
        std::sqrt(5.0 / 3.0);

    suite.check(
        std::abs(
            stats.standard_deviation -
            expected_stddev
        ) < 0.000001,
        "Sample standard deviation is correct"
    );

    suite.check(
        stats.final_value == 4.0,
        "Final loss is correct"
    );

    // --------------------------------------------------
    // Test 5: Single-value statistics
    // --------------------------------------------------

    const LossStatistics single =
        summarize_losses(
            {3.0}
        );

    suite.check(
        single.count == 1 &&
        single.mean == 3.0 &&
        single.standard_deviation == 0.0,
        "Single-value statistics are valid"
    );

    // --------------------------------------------------
    // Test 6: Invalid statistics
    // --------------------------------------------------

    suite.check_throws<std::invalid_argument>(
        [] {
            summarize_losses({});
        },
        "Reject empty loss statistics"
    );

    suite.check_throws<std::invalid_argument>(
        [] {
            summarize_losses({
                1.0,
                std::numeric_limits<double>::infinity()
            });
        },
        "Reject non-finite loss statistics"
    );

    // --------------------------------------------------
    // Test 7: Scheduled training
    // --------------------------------------------------

    Sequential model;

    model.add_linear(
        1,
        1,
        42
    );

    Dataset training_data;

    training_data.add(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 1.0f)
    );

    Dataset validation_data;

    // Training moves the bias toward 1.
    // Validation prefers a bias of 0.
    validation_data.add(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 0.0f)
    );

    TrainingConfig config;

    config.epochs = 10;

    config.batch_size = 1;

    config.learning_rate = 0.1f;

    config.shuffle = false;

    config.seed = 42;

    config.early_stopping.patience = 2;

    config.early_stopping.min_delta = 0.0;

    config.early_stopping.restore_best = true;

    StepScheduleConfig training_schedule;

    training_schedule.step_size = 1;

    training_schedule.decay_factor = 0.5f;

    training_schedule.minimum_rate = 0.001f;

    const ScheduledTrainingReport report =
        train_scheduled(
            model,
            training_data,
            validation_data,
            config,
            training_schedule
        );

    suite.check(
        !report.epochs.empty(),
        "Scheduled training records epochs"
    );

    suite.check(
        report.epochs.size() == 3,
        "Scheduled training respects early stopping"
    );

    suite.check(
        report.stopped_early,
        "Scheduled training reports early stopping"
    );

    suite.check(
        report.best_epoch == 1,
        "Scheduled training records best epoch"
    );

    // --------------------------------------------------
    // Test 8: Recorded learning rates
    // --------------------------------------------------

    bool rates_correct =
        report.epochs.size() == 3;

    if (rates_correct) {

        rates_correct =
            std::abs(
                report.epochs[0].learning_rate -
                0.1f
            ) < 0.000001f &&

            std::abs(
                report.epochs[1].learning_rate -
                0.05f
            ) < 0.000001f &&

            std::abs(
                report.epochs[2].learning_rate -
                0.025f
            ) < 0.000001f;
    }

    suite.check(
        rates_correct,
        "Training records scheduled learning rates"
    );

    // --------------------------------------------------
    // Test 9: Best model restoration
    // --------------------------------------------------

    const ValidationMetrics restored =
        evaluate(
            model,
            validation_data
        );

    suite.check(
        std::abs(
            restored.mean_squared_error_sum -
            report.best_validation_loss
        ) < 0.000001,
        "Scheduled training restores best parameters"
    );

    // --------------------------------------------------
    // Test 10: Training statistics
    // --------------------------------------------------

    suite.check(
        report.training_statistics.count ==
            report.epochs.size(),
        "Training statistics include every epoch"
    );

    suite.check(
        report.validation_statistics.count ==
            report.epochs.size(),
        "Validation statistics include every epoch"
    );

    suite.check(
        std::isfinite(
            report.training_statistics.mean
        ) &&
        std::isfinite(
            report.validation_statistics.mean
        ),
        "Training statistics are finite"
    );

    // --------------------------------------------------
    // Test 11: CSV report
    // --------------------------------------------------

    std::stringstream csv;

    write_scheduled_report(
        csv,
        report
    );

    const std::string csv_text =
        csv.str();

    suite.check(
        csv_text.find(
            "epoch,learning_rate,training_loss,"
            "validation_sse,validation_mae,"
            "validation_samples,improved"
        ) == 0,
        "CSV report contains expected columns"
    );

    suite.check(
        csv_text.find('\n') !=
            std::string::npos,
        "CSV report contains rows"
    );

    // --------------------------------------------------
    // Test 12: Training summary
    // --------------------------------------------------

    std::stringstream summary;

    write_training_summary(
        summary,
        report
    );

    suite.check(
        summary.str().find(
            "Best validation loss:"
        ) != std::string::npos,
        "Training summary contains best validation loss"
    );

    suite.check(
        summary.str().find(
            "Standard deviation:"
        ) != std::string::npos,
        "Training summary contains standard deviation"
    );

    // --------------------------------------------------
    // Test 13: Empty datasets
    // --------------------------------------------------

    Dataset empty;

    suite.check_throws<std::invalid_argument>(
        [&] {
            train_scheduled(
                model,
                empty,
                validation_data,
                config,
                training_schedule
            );
        },
        "Scheduled training rejects empty training data"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            train_scheduled(
                model,
                training_data,
                empty,
                config,
                training_schedule
            );
        },
        "Scheduled training rejects empty validation data"
    );

    suite.summary();

    return suite.passed();
}