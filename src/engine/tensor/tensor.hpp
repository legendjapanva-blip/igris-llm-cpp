
#pragma once

#include <cstddef>
#include <vector>

namespace igris::engine {

class Tensor {
public:
          // Tensor arithmetic

    Tensor operator+(const Tensor& other) const;

    Tensor operator-(const Tensor& other) const;

    Tensor operator*(const Tensor& other) const;

    Tensor operator*(float scalar) const;

    Tensor matmul(const Tensor& other) const;

    Tensor transpose() const;

Tensor reshape(
    const std::vector<std::size_t>& new_shape
) const;

float sum() const;

float mean() const;
    

    Tensor() = default;

    explicit Tensor(
        const std::vector<std::size_t>& shape
    );

    Tensor(
        const std::vector<std::size_t>& shape,
        float initial_value
    );

    const std::vector<std::size_t>& shape() const;
    const std::vector<std::size_t>& strides() const;

    std::size_t size() const;
    std::size_t dimensions() const;

    float& operator[](std::size_t index);
    const float& operator[](std::size_t index) const;

    float& at(
        const std::vector<std::size_t>& coordinates
    );

    const float& at(
        const std::vector<std::size_t>& coordinates
    ) const;

    float* data();
    const float* data() const;

private:

    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::vector<float> data_;

    static std::size_t calculate_size(
        const std::vector<std::size_t>& shape
    );

    void calculate_strides();

    std::size_t calculate_offset(
        const std::vector<std::size_t>& coordinates
    ) const;
};

}

