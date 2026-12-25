#include "training/loss.hpp"

#include <stdexcept>

namespace igris::training {

igris::engine::Variable squared_error_loss(
    const igris::engine::Variable& prediction,
    const igris::engine::Variable& target
) {

    if (prediction.data().shape() != target.data().shape()) {
        throw std::invalid_argument(
            "Prediction and target shapes must match."
        );
    }

    igris::engine::Variable difference = prediction - target;

    igris::engine::Variable squared = difference * difference;

    return squared.sum();
}

}