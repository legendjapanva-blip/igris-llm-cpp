
#pragma once

#include <memory>

namespace igris::engine {

class Value {
public:

    explicit Value(float value);

    float data() const;
    float grad() const;

    void backward();

    

    Value pow(float exponent) const;
    Value relu() const;

    friend Value operator+(const Value& a, const Value& b);
    friend Value operator-(const Value& a, const Value& b);
    friend Value operator*(const Value& a, const Value& b);
    friend Value operator/(const Value& a, const Value& b);

    friend Value operator+(const Value& a, float scalar);
    friend Value operator-(const Value& a, float scalar);
    friend Value operator*(const Value& a, float scalar);
    friend Value operator/(const Value& a, float scalar);

private:

    enum class Operation {
        NONE,
        ADD,
        SUBTRACT,
        MULTIPLY,
        DIVIDE,
        POWER,
        RELU,
    };

    struct Node {
        float data = 0.0f;
        float grad = 0.0f;

        float exponent = 1.0f;

        Operation operation = Operation::NONE;

        std::shared_ptr<Node> left;
        std::shared_ptr<Node> right;
    };

    std::shared_ptr<Node> node_;

    explicit Value(std::shared_ptr<Node> node);
};

}
 