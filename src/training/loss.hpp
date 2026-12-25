#pragma once

#include "engine/autograd/variable.hpp"

namespace igris::training {

igris::engine::Variable squared_error_loss(
    const igris::engine::Variable& prediction,
    const igris::engine::Variable& target
);

}