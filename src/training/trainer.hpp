 
#pragma once

#include "model/sequential.hpp"
#include "training/sgd.hpp"

#include <cstddef>
#include <vector>

namespace igris::training {

class DataLoader;
struct TrainingSample;

class Trainer {
public:
    Trainer(
        igris::model::Sequential& model,
        SGD& optimizer
    );

    // Existing single-sample training
    float train_step(
        const igris::engine::Tensor& input,
        const igris::engine::Tensor& target
    );

    // New mini-batch training
    float train_batch(
        const std::vector<const TrainingSample*>& batch
    );

    // Existing training interface
    std::vector<float> train(
        const igris::engine::Tensor& input,
        const igris::engine::Tensor& target,
        std::size_t epochs
    );

    // New dataset training interface
    std::vector<float> train(
        DataLoader& loader,
        std::size_t epochs
    );

private:
    igris::model::Sequential& model_;
    SGD& optimizer_;
};

}
