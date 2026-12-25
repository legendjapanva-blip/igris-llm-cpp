#include <cstddef>
#include <exception>
#include <iostream>

bool run_tensor_tests();
bool run_value_tests();
bool run_variable_tests();
bool run_gradient_tests();

bool run_linear_tests();
bool run_embedding_tests();
bool run_relu_tests();
bool run_sigmoid_tests();
bool run_softmax_tests();
bool run_sequential_tests();

bool run_sgd_tests();
bool run_trainer_tests();
bool run_dataloader_tests();
bool run_batch_training_tests();

bool run_training_intelligence_tests();
bool run_training_config_tests();
bool run_numerical_tests();
bool run_training_schedule_tests();

bool run_model_persistence_tests();
bool run_iris_tests();

bool run_byte_tokenizer_tests();
bool run_bpe_tokenizer_tests();

bool run_transformer_tests();

int main() {
    struct TestEntry {
        const char* name;
        bool (*run)();
    };

    const TestEntry tests[] = {
        {"Tensor", run_tensor_tests},
        {"Value", run_value_tests},
        {"Variable", run_variable_tests},
        {"Gradients", run_gradient_tests},

        {"Linear", run_linear_tests},
        {"Embedding", run_embedding_tests},
        {"ReLU", run_relu_tests},
        {"Sigmoid", run_sigmoid_tests},
        {"Softmax", run_softmax_tests},
        {"Sequential", run_sequential_tests},

        {"SGD", run_sgd_tests},
        {"Trainer", run_trainer_tests},
        {"DataLoader", run_dataloader_tests},
        {"Batch Training", run_batch_training_tests},

        {"Training Intelligence", run_training_intelligence_tests},
        {"Training Config", run_training_config_tests},
        {"Numerical Improvements", run_numerical_tests},
        {"Training Schedule", run_training_schedule_tests},

        {"Model Persistence", run_model_persistence_tests},
        {"Iris Dataset", run_iris_tests},

        {"Byte Tokenizer", run_byte_tokenizer_tests},
        {"BPE Tokenizer", run_bpe_tokenizer_tests},

        {"Transformer", run_transformer_tests}
    };

    constexpr std::size_t count =
        sizeof(tests) / sizeof(tests[0]);

    bool results[count] = {};
    bool success = true;

    for (std::size_t i = 0; i < count; ++i) {
        try {
            results[i] = tests[i].run();

        } catch (const std::exception& error) {
            std::cerr
                << tests[i].name
                << " threw an exception: "
                << error.what() << '\n';

            results[i] = false;
        }

        if (!results[i]) {
            success = false;
        }
    }

    std::cout << "\n========== FINAL RESULT ==========\n";

    for (std::size_t i = 0; i < count; ++i) {
        std::cout
            << tests[i].name << ": "
            << (results[i] ? "PASS" : "FAIL")
            << '\n';
    }

    std::cout
        << "\nOverall: "
        << (success ? "ALL PASSED" : "FAILURES DETECTED")
        << '\n';

    return success ? 0 : 1;
}