#pragma once

#include "training/dataset.hpp"

#include <cstddef>
#include <random>
#include <vector>

namespace igris::training {

class DataLoader {
public:
    DataLoader(
        const Dataset& dataset,
        std::size_t batch_size,
        bool shuffle = true,
        unsigned int seed = 42
    );

    void reset();

    bool has_next() const;

    std::vector<const TrainingSample*> next();

    std::size_t batch_count() const;

    std::size_t current_position() const;

private:
    const Dataset& dataset_;

    std::size_t batch_size_;
    std::size_t position_;

    bool shuffle_;

    std::vector<std::size_t> indices_;

    std::mt19937 generator_;
};

}