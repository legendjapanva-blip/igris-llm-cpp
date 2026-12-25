#pragma once 

#include <cstddef>
#include <vector>

namespace igris::cuda_backend
{
    //row-major matrices:
    //A : roes X inner
    //B : inner X cols
    // Result: rows X cols
    std::vector<float> matrix_multiply(
        const std::vector<float>& a,
        const std::vector<float>& b,
        std::size_t rows,
        std::size_t inner,
        std::size_t cols
    );
}