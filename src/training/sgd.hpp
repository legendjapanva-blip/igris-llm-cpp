#pragma once

#include "engine/autograd/variable.hpp"

#include <vector>

namespace igris::training {

class SGD {
public:
    SGD(
        const std::vector<igris::engine::Variable*>& parameters,
        float learning_rate
    );

    void step();

    void set_learning_rate(float learning_rate);

    float learning_rate() const;

    std::size_t parameter_count() const;

private:
    std::vector<igris::engine::Variable*> parameters_;
    float learning_rate_;
};

}