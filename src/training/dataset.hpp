#pragma once

#include "engine/tensor/tensor.hpp"

#include <cstddef>
#include <vector>

namespace igris::training {

struct TrainingSample {
    igris::engine::Tensor input;
    igris::engine::Tensor target;
};

class Dataset {
public:
    void add(
        const igris::engine::Tensor& input,
        const igris::engine::Tensor& target
    );

    const TrainingSample& at(std::size_t index) const;

    std::size_t size() const;

    bool empty() const;

    void clear();

private:
    std::vector<TrainingSample> samples_;
};

}