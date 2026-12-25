 
#include "training/trainer.hpp"
#include "training/dataloader.hpp"
#include "training/loss.hpp"

#include <stdexcept>

namespace igris::training {

Trainer::Trainer(
    igris::model::Sequential& model,
    SGD& optimizer
)
    : model_(model),
      optimizer_(optimizer) {
}

// Single-sample training
float Trainer::train_step(
    const igris::engine::Tensor& input,
    const igris::engine::Tensor& target
) {
    igris::engine::Variable input_variable(input);

    igris::engine::Variable prediction =
        model_.forward(input_variable);

    igris::engine::Variable target_variable(target);

    igris::engine::Variable loss =
        squared_error_loss(prediction, target_variable);

    const float loss_value = loss.data()[0];

    loss.backward();

    optimizer_.step();

    return loss_value;
}

// Mini-batch training
float Trainer::train_batch(
    const std::vector<const TrainingSample*>& batch
) {
    if (batch.empty()) {
        throw std::invalid_argument(
            "Cannot train on an empty batch."
        );
    }

    igris::engine::Variable total_loss =
        igris::engine::Variable(
            igris::engine::Tensor({1}, 0.0f)
        );

    bool first_sample = true;

    for (const TrainingSample* sample : batch) {

        if (sample == nullptr) {
            throw std::invalid_argument(
                "Training batch contains a null sample."
            );
        }

        igris::engine::Variable input(sample->input);

        igris::engine::Variable prediction =
            model_.forward(input);

        igris::engine::Variable target(sample->target);

        igris::engine::Variable sample_loss =
            squared_error_loss(prediction, target);

        if (first_sample) {
            total_loss = sample_loss;
            first_sample = false;
        } else {
            total_loss = total_loss + sample_loss;
        }
    }

    // Calculate average loss across the batch.
    const float scale =
        1.0f / static_cast<float>(batch.size());

    igris::engine::Variable scale_variable(
        igris::engine::Tensor({1}, scale)
    );

    total_loss = total_loss * scale_variable;

    const float loss_value = total_loss.data()[0];

    // One backward pass for the entire batch.
    total_loss.backward();

    // One optimizer update for the entire batch.
    optimizer_.step();

    return loss_value;
}

// Existing single-sample epoch training
std::vector<float> Trainer::train(
    const igris::engine::Tensor& input,
    const igris::engine::Tensor& target,
    std::size_t epochs
) {
    if (epochs == 0) {
        throw std::invalid_argument(
            "Training requires at least one epoch."
        );
    }

    std::vector<float> history;
    history.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        history.push_back(train_step(input, target));
    }

    return history;
}

// Dataset-based epoch training
std::vector<float> Trainer::train(
    DataLoader& loader,
    std::size_t epochs
) {
    if (epochs == 0) {
        throw std::invalid_argument(
            "Training requires at least one epoch."
        );
    }

    std::vector<float> history;
    history.reserve(epochs);

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {

        loader.reset();

        float total_epoch_loss = 0.0f;
        std::size_t total_samples = 0;

        while (loader.has_next()) {

            auto batch = loader.next();

            const float batch_loss = train_batch(batch);

            total_epoch_loss +=
                batch_loss * static_cast<float>(batch.size());

            total_samples += batch.size();
        }

        if (total_samples == 0) {
            throw std::runtime_error(
                "Training epoch processed zero samples."
            );
        }

        const float average_loss =
            total_epoch_loss /
            static_cast<float>(total_samples);

        history.push_back(average_loss);
    }

    return history;
}

}
