#include "training/dataset.hpp"

#include <stdexcept>

namespace igris::training {

void Dataset::add(
    const igris::engine::Tensor& input,
    const igris::engine::Tensor& target
) {
    if (input.size() == 0 || target.size() == 0) {
        throw std::invalid_argument(
            "Dataset samples cannot contain empty tensors."
        );
    }

    samples_.push_back({input, target});
}

const TrainingSample& Dataset::at(std::size_t index) const {
    if (index >= samples_.size()) {
        throw std::out_of_range(
            "Dataset index out of range."
        );
    }

    return samples_[index];
}

std::size_t Dataset::size() const {
    return samples_.size();
}

bool Dataset::empty() const {
    return samples_.empty();
}

void Dataset::clear() {
    samples_.clear();
}

}