#include "test_utils.hpp"

#include "model/sequential.hpp"

#include "training/dataset.hpp"
#include "training/dataloader.hpp"
#include "training/sgd.hpp"
#include "training/trainer.hpp"
#include "training/training_intelligence.hpp"

#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

using igris::engine::Tensor;
using igris::model::Sequential;

using namespace igris::training;

bool run_training_intelligence_tests() {

    TestSuite suite;

    std::cout
        << "\n===== TRAINING INTELLIGENCE TESTS =====\n";

    // --------------------------------------------------
    // Test 1: Validation metrics
    // --------------------------------------------------

    Sequential model;

    model.add_linear(1, 1, 42);

    Dataset validation;

    // A zero input and zero initial bias produce zero.
    validation.add(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 2.0f)
    );

    validation.add(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 4.0f)
    );

    const ModelCheckpoint initial =
        capture_checkpoint(model);

    const ValidationMetrics metrics =
        evaluate(
            model,
            validation
        );

    suite.check(
        metrics.sample_count == 2,
        "Validation counts samples"
    );

    suite.check(
        metrics.element_count == 2,
        "Validation counts output elements"
    );

    // Average SSE = (4 + 16) / 2 = 10
    suite.check(
        std::abs(
            metrics.mean_squared_error_sum - 10.0
        ) < 0.000001,
        "Validation calculates average SSE"
    );

    // MAE = (2 + 4) / 2 = 3
    suite.check(
        std::abs(
            metrics.mean_absolute_error - 3.0
        ) < 0.000001,
        "Validation calculates MAE"
    );

    // --------------------------------------------------
    // Test 2: Validation does not update parameters
    // --------------------------------------------------

    const ModelCheckpoint after_validation =
        capture_checkpoint(model);

    bool unchanged =
        initial.parameters.size() ==
        after_validation.parameters.size();

    for (std::size_t i = 0;
         unchanged && i < initial.parameters.size();
         ++i) {

        const Tensor& before =
            initial.parameters[i];

        const Tensor& after =
            after_validation.parameters[i];

        if (before.shape() != after.shape()) {
            unchanged = false;
            break;
        }

        for (std::size_t j = 0;
             j < before.size();
             ++j) {

            if (before[j] != after[j]) {
                unchanged = false;
                break;
            }
        }
    }

    suite.check(
        unchanged,
        "Validation preserves model parameters"
    );

    // --------------------------------------------------
    // Test 3: Empty validation dataset
    // --------------------------------------------------

    Dataset empty_dataset;

    suite.check_throws<std::invalid_argument>(
        [&] {
            evaluate(
                model,
                empty_dataset
            );
        },
        "Validation rejects empty datasets"
    );

    // --------------------------------------------------
    // Test 4: Checkpoint serialization
    // --------------------------------------------------

    std::stringstream checkpoint_stream;

    checkpoint_stream.imbue(
        std::locale::classic()
    );

    save_checkpoint(
        checkpoint_stream,
        initial
    );

    suite.check(
        static_cast<bool>(checkpoint_stream),
        "Checkpoint serialization succeeds"
    );

    const ModelCheckpoint loaded =
        load_checkpoint(
            checkpoint_stream,
            model
        );

    bool identical =
        loaded.parameters.size() ==
        initial.parameters.size();

    for (std::size_t i = 0;
         identical && i < initial.parameters.size();
         ++i) {

        const Tensor& expected =
            initial.parameters[i];

        const Tensor& actual =
            loaded.parameters[i];

        if (expected.shape() != actual.shape()) {
            identical = false;
            break;
        }

        for (std::size_t j = 0;
             j < expected.size();
             ++j) {

            if (expected[j] != actual[j]) {
                identical = false;
                break;
            }
        }
    }

    suite.check(
        identical,
        "Checkpoint round trip preserves parameters"
    );

    // --------------------------------------------------
    // Test 5: Checkpoint restoration
    // --------------------------------------------------

    SGD optimizer(
        model.parameters(),
        0.05f
    );

    Trainer trainer(
        model,
        optimizer
    );

    trainer.train_step(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 1.0f)
    );

    const double changed_loss =
        evaluate(
            model,
            validation
        ).mean_squared_error_sum;

    suite.check(
        std::abs(changed_loss - 10.0) > 0.0001,
        "Training changes model parameters"
    );

    restore_checkpoint(
        model,
        loaded
    );

    const double restored_loss =
        evaluate(
            model,
            validation
        ).mean_squared_error_sum;

    suite.check(
        std::abs(restored_loss - 10.0) < 0.000001,
        "Checkpoint restoration recovers original prediction"
    );

    // Verify that existing optimizer pointers remain usable.
    const float next_loss =
        trainer.train_step(
            Tensor({1, 1}, 0.0f),
            Tensor({1, 1}, 1.0f)
        );

    suite.check(
        std::isfinite(next_loss),
        "Optimizer remains usable after restoration"
    );

    // --------------------------------------------------
    // Test 6: Invalid checkpoint rejection
    // --------------------------------------------------

    ModelCheckpoint invalid_checkpoint =
        initial;

    invalid_checkpoint.parameters.pop_back();

    suite.check_throws<std::invalid_argument>(
        [&] {
            restore_checkpoint(
                model,
                invalid_checkpoint
            );
        },
        "Restore rejects incorrect parameter count"
    );

    ModelCheckpoint invalid_shape =
        initial;

    invalid_shape.parameters[0] =
        Tensor({2, 2}, 0.0f);

    suite.check_throws<std::invalid_argument>(
        [&] {
            restore_checkpoint(
                model,
                invalid_shape
            );
        },
        "Restore rejects incorrect tensor shape"
    );

    std::stringstream malformed(
        "INVALID_CHECKPOINT\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            load_checkpoint(
                malformed,
                model
            );
        },
        "Loader rejects invalid checkpoint header"
    );

    // --------------------------------------------------
    // Test 7: Early stopping
    // --------------------------------------------------

    Sequential early_model;

    early_model.add_linear(
        1,
        1,
        42
    );

    SGD early_optimizer(
        early_model.parameters(),
        0.05f
    );

    Trainer early_trainer(
        early_model,
        early_optimizer
    );

    Dataset training_data;

    training_data.add(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 1.0f)
    );

    Dataset early_validation;

    // Training moves the bias toward 1.
    // Validation prefers a bias of 0.
    early_validation.add(
        Tensor({1, 1}, 0.0f),
        Tensor({1, 1}, 0.0f)
    );

    DataLoader loader(
        training_data,
        1,
        false
    );

    TrainingIntelligenceConfig config;

    config.epochs = 20;

    config.early_stopping.patience = 2;

    config.early_stopping.min_delta = 0.0;

    config.early_stopping.restore_best = true;

    const TrainingReport report =
        train_with_validation(
            early_trainer,
            early_model,
            loader,
            early_validation,
            config
        );

    suite.check(
        report.stopped_early,
        "Early stopping activates"
    );

    suite.check(
        report.best_epoch == 1,
        "Early stopping records best epoch"
    );

    suite.check(
        report.epochs.size() == 3,
        "Patience stops training after two non-improving epochs"
    );

    const ValidationMetrics best_restored =
        evaluate(
            early_model,
            early_validation
        );

    suite.check(
        std::abs(
            best_restored.mean_squared_error_sum -
            report.best_validation_loss
        ) < 0.000001,
        "Best checkpoint is restored"
    );

    // --------------------------------------------------
    // Test 8: Training report
    // --------------------------------------------------

    std::stringstream csv;

    write_training_report(
        csv,
        report
    );

    const std::string csv_text =
        csv.str();

    suite.check(
        csv_text.find(
            "epoch,training_loss,validation_sse,"
            "validation_mae,validation_samples,improved"
        ) == 0,
        "CSV report contains expected columns"
    );

    suite.check(
        csv_text.find('\n') != std::string::npos,
        "CSV report contains rows"
    );

    // --------------------------------------------------
    // Test 9: Configuration validation
    // --------------------------------------------------

    TrainingIntelligenceConfig invalid_config =
        config;

    invalid_config.epochs = 0;

    suite.check_throws<std::invalid_argument>(
        [&] {
            train_with_validation(
                early_trainer,
                early_model,
                loader,
                early_validation,
                invalid_config
            );
        },
        "Training rejects zero epochs"
    );

    invalid_config = config;

    invalid_config.early_stopping.patience = 0;

    suite.check_throws<std::invalid_argument>(
        [&] {
            train_with_validation(
                early_trainer,
                early_model,
                loader,
                early_validation,
                invalid_config
            );
        },
        "Training rejects zero patience"
    );

    suite.summary();

    return suite.passed();
}