#include "engine/tensor/tensor.hpp"

#include <limits>
#include <stdexcept>

namespace igris::engine {

std::size_t Tensor::calculate_size(
    const std::vector<std::size_t>& shape
) {
    if (shape.empty()) {
        throw std::invalid_argument(
            "Tensor shape cannot be empty."
        );
    }

    std::size_t total = 1;

    for (const std::size_t dimension : shape) {
        if (dimension == 0) {
            throw std::invalid_argument(
                "Tensor dimensions cannot be zero."
            );
        }

        if (total >
            std::numeric_limits<std::size_t>::max() /
                dimension) {
            throw std::overflow_error(
                "Tensor size overflow."
            );
        }

        total *= dimension;
    }

    return total;
}

Tensor::Tensor(
    const std::vector<std::size_t>& shape
)
    : shape_(shape),
      data_(calculate_size(shape), 0.0f) {
    calculate_strides();
}

Tensor::Tensor(
    const std::vector<std::size_t>& shape,
    float initial_value
)
    : shape_(shape),
      data_(calculate_size(shape), initial_value) {
    calculate_strides();
}

void Tensor::calculate_strides() {
    strides_.resize(shape_.size());

    std::size_t stride = 1;

    for (std::size_t i = shape_.size(); i-- > 0;) {
        strides_[i] = stride;
        stride *= shape_[i];
    }
}

std::size_t Tensor::calculate_offset(
    const std::vector<std::size_t>& coordinates
) const {
    if (coordinates.size() != shape_.size()) {
        throw std::invalid_argument(
            "Coordinate dimensions do not match tensor."
        );
    }

    std::size_t offset = 0;

    for (std::size_t i = 0;
         i < coordinates.size();
         ++i) {

        if (coordinates[i] >= shape_[i]) {
            throw std::out_of_range(
                "Tensor coordinate out of range."
            );
        }

        offset += coordinates[i] * strides_[i];
    }

    return offset;
}

const std::vector<std::size_t>& Tensor::shape() const {
    return shape_;
}

const std::vector<std::size_t>& Tensor::strides() const {
    return strides_;
}

std::size_t Tensor::size() const {
    return data_.size();
}

std::size_t Tensor::dimensions() const {
    return shape_.size();
}

float& Tensor::operator[](std::size_t index) {
    return data_.at(index);
}

const float& Tensor::operator[](
    std::size_t index
) const {
    return data_.at(index);
}

float& Tensor::at(
    const std::vector<std::size_t>& coordinates
) {
    return data_.at(
        calculate_offset(coordinates)
    );
}

const float& Tensor::at(
    const std::vector<std::size_t>& coordinates
) const {
    return data_.at(
        calculate_offset(coordinates)
    );
}

float* Tensor::data() {
    return data_.data();
}

const float* Tensor::data() const {
    return data_.data();
}

Tensor Tensor::operator+(
    const Tensor& other
) const {
    if (shape_ != other.shape_) {
        throw std::invalid_argument(
            "Tensor addition requires identical shapes."
        );
    }

    Tensor result(shape_);

    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = data_[i] + other.data_[i];
    }

    return result;
}

Tensor Tensor::operator-(
    const Tensor& other
) const {
    if (shape_ != other.shape_) {
        throw std::invalid_argument(
            "Tensor subtraction requires identical shapes."
        );
    }

    Tensor result(shape_);

    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = data_[i] - other.data_[i];
    }

    return result;
}

Tensor Tensor::operator*(
    const Tensor& other
) const {
    if (shape_ != other.shape_) {
        throw std::invalid_argument(
            "Element-wise multiplication requires identical shapes."
        );
    }

    Tensor result(shape_);

    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = data_[i] * other.data_[i];
    }

    return result;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor result(shape_);

    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = data_[i] * scalar;
    }

    return result;
}

Tensor Tensor::matmul(
    const Tensor& other
) const {
    if (dimensions() != 2 ||
        other.dimensions() != 2) {
        throw std::invalid_argument(
            "Matrix multiplication requires 2D tensors."
        );
    }

    const std::size_t rows = shape_[0];
    const std::size_t inner = shape_[1];

    const std::size_t other_inner = other.shape_[0];
    const std::size_t columns = other.shape_[1];

    if (inner != other_inner) {
        throw std::invalid_argument(
            "Matrix dimensions are incompatible."
        );
    }

    Tensor result({rows, columns}, 0.0f);

    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < columns; ++j) {

            // Accumulate products using double precision.
            double accumulated = 0.0;

            for (std::size_t k = 0; k < inner; ++k) {
                const double left =
                    static_cast<double>(
                        data_[i * inner + k]
                    );

                const double right =
                    static_cast<double>(
                        other.data_[k * columns + j]
                    );

                accumulated += left * right;
            }

            result.data_[i * columns + j] =
                static_cast<float>(accumulated);
        }
    }

    return result;
}

Tensor Tensor::transpose() const {
    if (dimensions() != 2) {
        throw std::invalid_argument(
            "Transpose currently requires a 2D tensor."
        );
    }

    Tensor result({shape_[1], shape_[0]});

    for (std::size_t i = 0; i < shape_[0]; ++i) {
        for (std::size_t j = 0; j < shape_[1]; ++j) {
            result.at({j, i}) = at({i, j});
        }
    }

    return result;
}

Tensor Tensor::reshape(
    const std::vector<std::size_t>& new_shape
) const {
    if (calculate_size(new_shape) != size()) {
        throw std::invalid_argument(
            "Reshape must preserve the total number of elements."
        );
    }

    Tensor result(new_shape);

    for (std::size_t i = 0; i < size(); ++i) {
        result[i] = data_[i];
    }

    return result;
}

float Tensor::sum() const {
    // Reduce in double precision.
    double total = 0.0;

    for (const float value : data_) {
        total += static_cast<double>(value);
    }

    return static_cast<float>(total);
}

float Tensor::mean() const {
    if (size() == 0) {
        throw std::runtime_error(
            "Cannot calculate mean of an empty tensor."
        );
    }

    // Divide before converting to float.
    double total = 0.0;

    for (const float value : data_) {
        total += static_cast<double>(value);
    }

    const double average =
        total / static_cast<double>(size());

    return static_cast<float>(average);
}

}