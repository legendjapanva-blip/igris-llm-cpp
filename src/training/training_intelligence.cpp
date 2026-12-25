#include "training/training_intelligence.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace igris::training {

using igris::engine::Tensor;
using igris::engine::Variable;
using igris::model::Sequential;

namespace {

void validate_tensor_values(
    const Tensor& tensor
) {
    if (tensor.size() == 0) {
        throw std::invalid_argument(
            "Checkpoint contains an empty tensor."
        );
    }

    for (std::size_t i = 0; i < tensor.size(); ++i) {
        if (!std::isfinite(tensor[i])) {
            throw std::invalid_argument(
                "Checkpoint contains a non-finite parameter."
            );
        }
    }
}

void validate_config(
    const TrainingIntelligenceConfig& config
) {
    if (config.epochs == 0) {
        throw std::invalid_argument(
            "Training requires at least one epoch."
        );
    }

    if (config.early_stopping.patience == 0) {
        throw std::invalid_argument(
            "Early stopping patience must be positive."
        );
    }

    if (!std::isfinite(
            config.early_stopping.min_delta
        ) ||
        config.early_stopping.min_delta < 0.0) {
        throw std::invalid_argument(
            "Minimum improvement must be finite and non-negative."
        );
    }
}

void require_output_success(
    const std::ostream& output
) {
    if (!output) {
        throw std::runtime_error(
            "Failed to write output stream."
        );
    }
}

}

// --------------------------------------------------
// Checkpoint capture
// --------------------------------------------------

ModelCheckpoint capture_checkpoint(
    Sequential& model
) {
    const auto parameters = model.parameters();

    if (parameters.empty()) {
        throw std::invalid_argument(
            "Cannot checkpoint a model without parameters."
        );
    }

    ModelCheckpoint checkpoint;

    checkpoint.parameters.reserve(
        parameters.size()
    );

    for (const Variable* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::runtime_error(
                "Model contains a null parameter."
            );
        }

        validate_tensor_values(
            parameter->data()
        );

        checkpoint.parameters.push_back(
            parameter->data()
        );
    }

    return checkpoint;
}

// --------------------------------------------------
// Checkpoint restoration
// --------------------------------------------------

void restore_checkpoint(
    Sequential& model,
    const ModelCheckpoint& checkpoint
) {
    const auto parameters = model.parameters();

    if (parameters.empty()) {
        throw std::invalid_argument(
            "Cannot restore a model without parameters."
        );
    }

    if (parameters.size() !=
        checkpoint.parameters.size()) {
        throw std::invalid_argument(
            "Checkpoint parameter count does not match model."
        );
    }

    // Validate everything before changing the model.
    for (std::size_t i = 0;
         i < parameters.size();
         ++i) {

        if (parameters[i] == nullptr) {
            throw std::runtime_error(
                "Model contains a null parameter."
            );
        }

        const Tensor& saved =
            checkpoint.parameters[i];

        if (parameters[i]->data().shape() !=
            saved.shape()) {
            throw std::invalid_argument(
                "Checkpoint tensor shape does not match model."
            );
        }

        validate_tensor_values(saved);
    }

    // Construct replacement Variables first.
    // This also resets their gradients.
    std::vector<Variable> replacements;

    replacements.reserve(
        parameters.size()
    );

    for (const Tensor& tensor :
         checkpoint.parameters) {
        replacements.emplace_back(tensor);
    }

    // The Variable objects remain at their original
    // addresses, preserving SGD parameter pointers.
    for (std::size_t i = 0;
         i < parameters.size();
         ++i) {

        *parameters[i] =
            std::move(replacements[i]);
    }
}

// --------------------------------------------------
// Checkpoint serialization
// --------------------------------------------------

void save_checkpoint(
    std::ostream& output,
    const ModelCheckpoint& checkpoint
) {
    if (checkpoint.parameters.empty()) {
        throw std::invalid_argument(
            "Cannot save an empty checkpoint."
        );
    }

    for (const Tensor& tensor :
         checkpoint.parameters) {
        validate_tensor_values(tensor);
    }

    // Use a fixed locale for portable decimal formatting.
    std::ostringstream buffer;

    buffer.imbue(
        std::locale::classic()
    );

    buffer << "IGRIS_N1_CHECKPOINT_V1\n";

    buffer << checkpoint.parameters.size()
           << '\n';

    buffer << std::setprecision(
        std::numeric_limits<float>::max_digits10
    );

    for (const Tensor& tensor :
         checkpoint.parameters) {

        buffer << tensor.dimensions();

        for (std::size_t dimension :
             tensor.shape()) {
            buffer << ' ' << dimension;
        }

        buffer << '\n';

        for (std::size_t i = 0;
             i < tensor.size();
             ++i) {

            if (i != 0) {
                buffer << ' ';
            }

            buffer << tensor[i];
        }

        buffer << '\n';
    }

    if (!buffer) {
        throw std::runtime_error(
            "Failed to serialize checkpoint."
        );
    }

    output << buffer.str();

    require_output_success(output);
}

// --------------------------------------------------
// Checkpoint deserialization
// --------------------------------------------------

ModelCheckpoint load_checkpoint(
    std::istream& input,
    Sequential& model
) {
    const auto parameters = model.parameters();

    if (parameters.empty()) {
        throw std::invalid_argument(
            "Cannot load a checkpoint for an empty model."
        );
    }

    std::string version;

    if (!(input >> version) ||
        version != "IGRIS_N1_CHECKPOINT_V1") {
        throw std::runtime_error(
            "Invalid checkpoint header."
        );
    }

    std::size_t parameter_count = 0;

    if (!(input >> parameter_count)) {
        throw std::runtime_error(
            "Invalid checkpoint parameter count."
        );
    }

    if (parameter_count != parameters.size()) {
        throw std::runtime_error(
            "Checkpoint parameter count does not match model."
        );
    }

    ModelCheckpoint checkpoint;

    checkpoint.parameters.reserve(
        parameter_count
    );

    for (std::size_t i = 0;
         i < parameter_count;
         ++i) {

        const auto& expected_shape =
            parameters[i]->data().shape();

        std::size_t rank = 0;

        if (!(input >> rank) ||
            rank != expected_shape.size()) {
            throw std::runtime_error(
                "Checkpoint tensor rank mismatch."
            );
        }

        for (std::size_t dimension :
             expected_shape) {

            std::size_t saved_dimension = 0;

            if (!(input >> saved_dimension) ||
                saved_dimension != dimension) {
                throw std::runtime_error(
                    "Checkpoint tensor shape mismatch."
                );
            }
        }

        // Allocate using the existing model shape.
        Tensor tensor(expected_shape);

        for (std::size_t j = 0;
             j < tensor.size();
             ++j) {

            if (!(input >> tensor[j]) ||
                !std::isfinite(tensor[j])) {
                throw std::runtime_error(
                    "Invalid checkpoint parameter value."
                );
            }
        }

        checkpoint.parameters.push_back(
            std::move(tensor)
        );
    }

    input >> std::ws;

    if (input.bad()) {
        throw std::runtime_error(
            "Failed to read checkpoint."
        );
    }

    if (input.peek() !=
        std::char_traits<char>::eof()) {
        throw std::runtime_error(
            "Checkpoint contains unexpected trailing data."
        );
    }

    return checkpoint;
}

// --------------------------------------------------
// Validation engine
// --------------------------------------------------

ValidationMetrics evaluate(
    const Sequential& model,
    const Dataset& dataset
) {
    if (dataset.empty()) {
        throw std::invalid_argument(
            "Validation requires a non-empty dataset."
        );
    }

    ValidationMetrics metrics;

    double total_squared_error = 0.0;
    double total_absolute_error = 0.0;

    for (std::size_t i = 0;
         i < dataset.size();
         ++i) {

        const TrainingSample& sample =
            dataset.at(i);

        Variable input(sample.input);

        Variable prediction =
            model.forward(input);

        const Tensor& predicted =
            prediction.data();

        const Tensor& target =
            sample.target;

        if (predicted.shape() != target.shape()) {
            throw std::invalid_argument(
                "Validation prediction and target shapes must match."
            );
        }

        for (std::size_t j = 0;
             j < predicted.size();
             ++j) {

            const double difference =
                static_cast<double>(predicted[j]) -
                static_cast<double>(target[j]);

            if (!std::isfinite(difference)) {
                throw std::runtime_error(
                    "Validation encountered a non-finite value."
                );
            }

            total_squared_error +=
                difference * difference;

            total_absolute_error +=
                std::abs(difference);
        }

        ++metrics.sample_count;

        metrics.element_count += predicted.size();
    }

    metrics.mean_squared_error_sum =
        total_squared_error /
        static_cast<double>(
            metrics.sample_count
        );

    metrics.mean_absolute_error =
        total_absolute_error /
        static_cast<double>(
            metrics.element_count
        );

    if (!std::isfinite(
            metrics.mean_squared_error_sum
        ) ||
        !std::isfinite(
            metrics.mean_absolute_error
        )) {
        throw std::runtime_error(
            "Validation metrics are non-finite."
        );
    }

    return metrics;
}

// --------------------------------------------------
// Training with validation and early stopping
// --------------------------------------------------

TrainingReport train_with_validation(
    Trainer& trainer,
    Sequential& model,
    DataLoader& training_loader,
    const Dataset& validation_dataset,
    const TrainingIntelligenceConfig& config
) {
    validate_config(config);

    if (validation_dataset.empty()) {
        throw std::invalid_argument(
            "Validation dataset cannot be empty."
        );
    }

    TrainingReport report;

    report.best_validation_loss =
        std::numeric_limits<double>::infinity();

    ModelCheckpoint best_checkpoint;

    std::size_t epochs_without_improvement = 0;

    for (std::size_t epoch_index = 0;
         epoch_index < config.epochs;
         ++epoch_index) {

        // Use the existing trainer for one epoch.
        const std::vector<float> history =
            trainer.train(
                training_loader,
                1
            );

        const double training_loss =
            static_cast<double>(
                history.at(0)
            );

        if (!std::isfinite(training_loss)) {
            throw std::runtime_error(
                "Training produced a non-finite loss."
            );
        }

        const ValidationMetrics validation =
            evaluate(
                model,
                validation_dataset
            );

        const double validation_loss =
            validation.mean_squared_error_sum;

        const bool improved =
            report.best_epoch == 0 ||
            validation_loss <
                report.best_validation_loss -
                config.early_stopping.min_delta;

        if (improved) {

            best_checkpoint =
                capture_checkpoint(model);

            report.best_epoch =
                epoch_index + 1;

            report.best_validation_loss =
                validation_loss;

            epochs_without_improvement = 0;

        } else {

            ++epochs_without_improvement;
        }

        EpochReport epoch_report;

        epoch_report.epoch =
            epoch_index + 1;

        epoch_report.training_loss =
            training_loss;

        epoch_report.validation =
            validation;

        epoch_report.improved =
            improved;

        report.epochs.push_back(
            epoch_report
        );

        if (epochs_without_improvement >=
            config.early_stopping.patience) {

            report.stopped_early =
                epoch_index + 1 < config.epochs;

            break;
        }
    }

    if (config.early_stopping.restore_best &&
        report.best_epoch != 0) {

        restore_checkpoint(
            model,
            best_checkpoint
        );
    }

    return report;
}

// --------------------------------------------------
// CSV report
// --------------------------------------------------

void write_training_report(
    std::ostream& output,
    const TrainingReport& report
) {
    std::ostringstream buffer;

    buffer.imbue(
        std::locale::classic()
    );

    buffer << std::setprecision(
        std::numeric_limits<double>::max_digits10
    );

    buffer
        << "epoch,"
        << "training_loss,"
        << "validation_sse,"
        << "validation_mae,"
        << "validation_samples,"
        << "improved\n";

    for (const EpochReport& epoch :
         report.epochs) {

        buffer
            << epoch.epoch << ','
            << epoch.training_loss << ','
            << epoch.validation.mean_squared_error_sum << ','
            << epoch.validation.mean_absolute_error << ','
            << epoch.validation.sample_count << ','
            << (epoch.improved ? 1 : 0)
            << '\n';
    }

    if (!buffer) {
        throw std::runtime_error(
            "Failed to format training report."
        );
    }

    output << buffer.str();

    require_output_success(output);
}

}