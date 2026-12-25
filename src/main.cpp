#include "data/iris.hpp"
#include "model/inference.hpp"
#include "model/model_io.hpp"
#include "model/sequential.hpp"
#include "training/training_schedule.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <stdexcept>
#include <string>

namespace {

using igris::engine::Tensor;
using igris::model::Sequential;
using igris::training::Dataset;

std::size_t argmax(const Tensor& tensor) {
    if (tensor.size() == 0) {
        throw std::invalid_argument("Empty tensor.");
    }

    std::size_t best = 0;

    for (std::size_t i = 0; i < tensor.size(); ++i) {
        if (!std::isfinite(tensor[i])) {
            throw std::runtime_error("Non-finite prediction.");
        }

        if (tensor[i] > tensor[best]) {
            best = i;
        }
    }

    return best;
}

double accuracy(const Sequential& model, const Dataset& dataset) {
    if (dataset.empty()) {
        throw std::invalid_argument("Empty test dataset.");
    }

    std::size_t correct = 0;

    for (std::size_t i = 0; i < dataset.size(); ++i) {
        const auto& sample = dataset.at(i);
        const Tensor prediction =
            igris::model::predict(model, sample.input);

        if (prediction.shape() != sample.target.shape()) {
            throw std::runtime_error("Prediction shape mismatch.");
        }

        if (argmax(prediction) == argmax(sample.target)) {
            ++correct;
        }
    }

    return static_cast<double>(correct) /
           static_cast<double>(dataset.size());
}

void finish_file(std::ofstream& file) {
    file.close();

    if (!file) {
        throw std::runtime_error("Failed to finish writing output.");
    }
}

void verify_predictions(
    const Sequential& original,
    const Sequential& loaded,
    const Dataset& dataset
) {
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        const auto& input = dataset.at(i).input;

        const Tensor a = igris::model::predict(original, input);
        const Tensor b = igris::model::predict(loaded, input);

        if (a.shape() != b.shape()) {
            throw std::runtime_error("Reloaded output shape differs.");
        }

        for (std::size_t j = 0; j < a.size(); ++j) {
            if (std::abs(a[j] - b[j]) > 0.000001f) {
                throw std::runtime_error("Reloaded predictions differ.");
            }
        }
    }
}

}

int main(int argc, char* argv[]) {
    try {
        using namespace igris::training;

        if (argc > 3) {
            throw std::invalid_argument(
                "Usage: igris_n1 [dataset_path] [output_directory]"
            );
        }

        const std::filesystem::path dataset_path =
            argc >= 2 ? argv[1] : "data/iris.data";

        const std::filesystem::path output_directory =
            argc >= 3 ? argv[2] : "checkpoints/iris_run";

        std::cout
            << "====================================\n"
            << "             IGRIS-N1\n"
            << "       END-TO-END TRAINING\n"
            << "====================================\n";

        TrainingConfig config;
        config.epochs = 120;
        config.batch_size = 8;
        config.learning_rate = 0.05f;
        config.shuffle = true;
        config.seed = 42;
        config.early_stopping.patience = 25;
        config.early_stopping.min_delta = 0.00001;
        config.early_stopping.restore_best = true;

        StepScheduleConfig schedule;
        schedule.step_size = 40;
        schedule.decay_factor = 0.5f;
        schedule.minimum_rate = 0.005f;

        std::ifstream dataset_file(dataset_path);

        if (!dataset_file) {
            throw std::runtime_error(
                "Cannot open dataset: " + dataset_path.string()
            );
        }

        const auto split =
            igris::data::load_iris(dataset_file, config.seed);

        std::cout
            << "Training samples: " << split.training.size() << '\n'
            << "Validation samples: " << split.validation.size() << '\n'
            << "Test samples: " << split.test.size() << '\n';

        Sequential model;

        model.add_linear(4, 8, config.seed)
             .add_relu()
             .add_linear(8, 3, config.seed + 1)
             .add_softmax();

        const auto initial = evaluate(model, split.validation);

        std::cout
            << "Initial validation SSE: "
            << initial.mean_squared_error_sum << '\n'
            << "Training started...\n";

        const ScheduledTrainingReport report =
            train_scheduled(
                model,
                split.training,
                split.validation,
                config,
                schedule
            );

        std::cout
            << "Training completed.\n"
            << "Completed epochs: " << report.epochs.size() << '\n'
            << "Best epoch: " << report.best_epoch << '\n'
            << "Best validation SSE: "
            << report.best_validation_loss << '\n';

        std::filesystem::create_directories(output_directory);

        const auto model_path = output_directory / "model.txt";

        {
            std::ofstream file(model_path);
            if (!file) {
                throw std::runtime_error("Cannot open model output.");
            }

            igris::model::save_model(file, model);
            finish_file(file);
        }

        {
            std::ofstream file(output_directory / "epochs.csv");
            if (!file) {
                throw std::runtime_error("Cannot open CSV output.");
            }

            write_scheduled_report(file, report);
            finish_file(file);
        }

        {
            std::ofstream file(output_directory / "summary.txt");
            if (!file) {
                throw std::runtime_error("Cannot open summary output.");
            }

            write_training_summary(file, report);

            file << "\nSchedule settings\n"
                 << "Step size: " << schedule.step_size << '\n'
                 << "Decay factor: " << schedule.decay_factor << '\n'
                 << "Minimum rate: " << schedule.minimum_rate << '\n';

            finish_file(file);
        }

        {
            std::ofstream file(
                output_directory / "training_config.txt"
            );

            if (!file) {
                throw std::runtime_error(
                    "Cannot open configuration output."
                );
            }

            save_training_config(file, config);
            finish_file(file);
        }

        std::ifstream saved_model(model_path);
        saved_model.imbue(std::locale::classic());

        if (!saved_model) {
            throw std::runtime_error("Cannot open saved model.");
        }

        Sequential loaded = igris::model::load_model(saved_model);
        saved_model.close();

        std::cout << "Model saved and reloaded.\n";

        verify_predictions(model, loaded, split.test);

        std::cout << "Prediction consistency verified.\n";

        const auto metrics = evaluate(loaded, split.test);
        const double test_accuracy = accuracy(loaded, split.test);

        {
            std::ofstream file(
                output_directory / "test_results.txt"
            );

            if (!file) {
                throw std::runtime_error(
                    "Cannot open test results output."
                );
            }

            file.imbue(std::locale::classic());

            file << std::setprecision(10)
                 << "Test samples: " << split.test.size() << '\n'
                 << "Test SSE: "
                 << metrics.mean_squared_error_sum << '\n'
                 << "Test MAE: "
                 << metrics.mean_absolute_error << '\n'
                 << "Test accuracy: " << test_accuracy << '\n'
                 << "Best epoch: " << report.best_epoch << '\n';

            finish_file(file);
        }

        std::cout
            << std::fixed << std::setprecision(6)
            << "\nTest SSE: " << metrics.mean_squared_error_sum << '\n'
            << "Test MAE: " << metrics.mean_absolute_error << '\n'
            << "Test accuracy: " << test_accuracy * 100.0 << "%\n";

        const auto& example = split.test.at(0);
        const Tensor prediction =
            igris::model::predict(loaded, example.input);

        std::cout
            << "\nExample prediction\n"
            << "Predicted: "
            << igris::data::iris_labels[argmax(prediction)] << '\n'
            << "Actual: "
            << igris::data::iris_labels[argmax(example.target)] << '\n';

        std::cout
            << "\nOutput directory: "
            << output_directory.string() << '\n'
            << "M3.15 pipeline completed.\n";

        return 0;

    } catch (const std::exception& error) {
        std::cerr << "IGRIS-N1 error: " << error.what() << '\n';
        return 1;
    }
}