#include "training/dataloader.hpp"

#include <algorithm>
#include <stdexcept>

namespace igris::training {

DataLoader::DataLoader(
    const Dataset& dataset,
    std::size_t batch_size,
    bool shuffle,
    unsigned int seed
)
    : dataset_(dataset),
      batch_size_(batch_size),
      position_(0),
      shuffle_(shuffle),
      generator_(seed) {

    if (dataset_.empty()) {
        throw std::invalid_argument(
            "DataLoader requires a non-empty dataset."
        );
    }

    if (batch_size_ == 0) {
        throw std::invalid_argument(
            "Batch size must be greater than zero."
        );
    }

    reset();
}

void DataLoader::reset() {
    indices_.resize(dataset_.size());

    for (std::size_t i = 0; i < indices_.size(); ++i) {
        indices_[i] = i;
    }

    if (shuffle_) {
        std::shuffle(
            indices_.begin(),
            indices_.end(),
            generator_
        );
    }

    position_ = 0;
}

bool DataLoader::has_next() const {
    return position_ < indices_.size();
}

std::vector<const TrainingSample*> DataLoader::next() {
    if (!has_next()) {
        throw std::out_of_range(
            "No more batches available."
        );
    }

    std::vector<const TrainingSample*> batch;

    const std::size_t end = std::min(
        position_ + batch_size_,
        indices_.size()
    );

    batch.reserve(end - position_);

    while (position_ < end) {
        batch.push_back(
            &dataset_.at(indices_[position_])
        );

        ++position_;
    }

    return batch;
}

std::size_t DataLoader::batch_count() const {
    return (
        dataset_.size() + batch_size_ - 1
    ) / batch_size_;
}

std::size_t DataLoader::current_position() const {
    return position_;
}

}