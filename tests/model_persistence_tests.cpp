#include "test_utils.hpp"

#include "engine/autograd/variable.hpp"
#include "engine/tensor/tensor.hpp"

#include "model/sequential.hpp"
#include "model/model_io.hpp"
#include "model/inference.hpp"

#include "training/training_intelligence.hpp"

#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using igris::engine::Tensor;
using igris::engine::Variable;

using igris::model::Sequential;
using igris::model::LayerType;
using igris::model::LayerSpec;
using igris::model::ModelLoadLimits;

using igris::model::save_model;
using igris::model::load_model;

using igris::model::predict;
using igris::model::predict_many;

using igris::training::ModelCheckpoint;
using igris::training::capture_checkpoint;

namespace {

bool tensors_equal(
    const Tensor& first,
    const Tensor& second,
    float tolerance = 0.000001f
) {
    if (first.shape() != second.shape()) {
        return false;
    }

    for (std::size_t i = 0;
         i < first.size();
         ++i) {

        if (!std::isfinite(first[i]) ||
            !std::isfinite(second[i]) ||
            std::abs(first[i] - second[i]) > tolerance) {
            return false;
        }
    }

    return true;
}

bool checkpoints_equal(
    const ModelCheckpoint& first,
    const ModelCheckpoint& second
) {
    if (first.parameters.size() !=
        second.parameters.size()) {
        return false;
    }

    for (std::size_t i = 0;
         i < first.parameters.size();
         ++i) {

        if (!tensors_equal(
                first.parameters[i],
                second.parameters[i],
                0.0f
            )) {
            return false;
        }
    }

    return true;
}

}

bool run_model_persistence_tests() {
    TestSuite suite;

    std::cout
        << "\n===== MODEL PERSISTENCE TESTS =====\n";

    // --------------------------------------------------
    // Test 1: Create a model
    // --------------------------------------------------

    Sequential model;

    model
        .add_linear(3, 4, 42)
        .add_relu()
        .add_linear(4, 2, 43)
        .add_softmax();

    suite.check(
        model.layer_count() == 4,
        "Model contains four layers"
    );

    // --------------------------------------------------
    // Test 2: Inspect architecture
    // --------------------------------------------------

    const std::vector<LayerSpec> architecture =
        model.architecture();

    suite.check(
        architecture.size() == 4,
        "Architecture contains every layer"
    );

    bool architecture_correct =
        architecture.size() == 4;

    if (architecture_correct) {
        architecture_correct =
            architecture[0].type == LayerType::LINEAR &&
            architecture[0].input_features == 3 &&
            architecture[0].output_features == 4 &&

            architecture[1].type == LayerType::RELU &&

            architecture[2].type == LayerType::LINEAR &&
            architecture[2].input_features == 4 &&
            architecture[2].output_features == 2 &&

            architecture[3].type == LayerType::SOFTMAX;
    }

    suite.check(
        architecture_correct,
        "Architecture describes layer types and dimensions"
    );

    // --------------------------------------------------
    // Test 3: Prepare an input
    // --------------------------------------------------

    Tensor input({1, 3});

    input[0] = 0.5f;
    input[1] = -1.0f;
    input[2] = 2.0f;

    const Tensor original_prediction =
        predict(
            model,
            input
        );

    suite.check(
        original_prediction.shape() ==
            std::vector<std::size_t>{1, 2},
        "Inference returns expected shape"
    );

    suite.check(
        std::abs(
            original_prediction.sum() - 1.0f
        ) < 0.00001f,
        "Softmax inference probabilities sum to one"
    );

    // --------------------------------------------------
    // Test 4: Change parameters through backpropagation
    // --------------------------------------------------

    // Use a separate scalar objective so the gradients
    // are generally nonzero.
    {
        Variable variable_input(input);

        Variable output =
            model.forward(variable_input);

        Variable loss =
            output * output;

        Variable scalar_loss =
            loss.sum();

        scalar_loss.backward();
    }

    const auto parameters =
        model.parameters();

    suite.check(
        parameters.size() == 4,
        "Model registers weights and biases"
    );

    // --------------------------------------------------
    // Test 5: Save model to a stream
    // --------------------------------------------------

    const ModelCheckpoint before_save =
        capture_checkpoint(model);

    std::stringstream model_stream;

    model_stream.imbue(
        std::locale::classic()
    );

    save_model(
        model_stream,
        model
    );

    suite.check(
        static_cast<bool>(model_stream),
        "Model serialization succeeds"
    );

    suite.check(
        model_stream.str().find(
            "IGRIS_N1_MODEL_V1"
        ) == 0,
        "Model file contains version header"
    );

    // --------------------------------------------------
    // Test 6: Reconstruct the model
    // --------------------------------------------------

    Sequential loaded_model =
        load_model(model_stream);

    suite.check(
        loaded_model.layer_count() ==
            model.layer_count(),
        "Loaded model has matching layer count"
    );

    const ModelCheckpoint after_load =
        capture_checkpoint(loaded_model);

    suite.check(
        checkpoints_equal(
            before_save,
            after_load
        ),
        "Loaded parameters exactly match saved parameters"
    );

    // --------------------------------------------------
    // Test 7: Prediction consistency
    // --------------------------------------------------

    const Tensor loaded_prediction =
        predict(
            loaded_model,
            input
        );

    suite.check(
        tensors_equal(
            original_prediction,
            loaded_prediction
        ),
        "Saved and loaded models produce matching predictions"
    );

    // --------------------------------------------------
    // Test 8: Inference preserves parameters
    // --------------------------------------------------

    const ModelCheckpoint before_inference =
        capture_checkpoint(loaded_model);

    predict(
        loaded_model,
        input
    );

    const ModelCheckpoint after_inference =
        capture_checkpoint(loaded_model);

    suite.check(
        checkpoints_equal(
            before_inference,
            after_inference
        ),
        "Inference preserves model parameters"
    );

    // --------------------------------------------------
    // Test 9: Multiple predictions
    // --------------------------------------------------

    Tensor second_input({1, 3});

    second_input[0] = -0.5f;
    second_input[1] = 0.25f;
    second_input[2] = 1.0f;

    const std::vector<Tensor> inputs = {
        input,
        second_input
    };

    const std::vector<Tensor> outputs =
        predict_many(
            loaded_model,
            inputs
        );

    suite.check(
        outputs.size() == 2,
        "Multiple inference returns two outputs"
    );

    if (outputs.size() == 2) {
        const Tensor expected_second =
            predict(
                loaded_model,
                second_input
            );

        suite.check(
            tensors_equal(
                outputs[0],
                loaded_prediction
            ),
            "First prediction matches single inference"
        );

        suite.check(
            tensors_equal(
                outputs[1],
                expected_second
            ),
            "Second prediction matches single inference"
        );
    }

    suite.check(
        predict_many(
            loaded_model,
            {}
        ).empty(),
        "Empty inference list returns no predictions"
    );

    // --------------------------------------------------
    // Test 10: Invalid model header
    // --------------------------------------------------

    std::stringstream bad_header(
        "INVALID_MODEL\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            load_model(bad_header);
        },
        "Reject invalid model header"
    );

    // --------------------------------------------------
    // Test 11: Unknown layer type
    // --------------------------------------------------

    std::stringstream unknown_layer(
        "IGRIS_N1_MODEL_V1\n"
        "1\n"
        "UNKNOWN\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            load_model(unknown_layer);
        },
        "Reject unknown layer type"
    );

    // --------------------------------------------------
    // Test 12: Invalid dimensions
    // --------------------------------------------------

    std::stringstream zero_dimension(
        "IGRIS_N1_MODEL_V1\n"
        "1\n"
        "LINEAR 0 2\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            load_model(zero_dimension);
        },
        "Reject zero Linear dimension"
    );

    // --------------------------------------------------
    // Test 13: Incompatible architecture
    // --------------------------------------------------

    std::stringstream incompatible(
        "IGRIS_N1_MODEL_V1\n"
        "3\n"
        "LINEAR 3 4\n"
        "RELU\n"
        "LINEAR 5 2\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            load_model(incompatible);
        },
        "Reject incompatible layer dimensions"
    );

    // --------------------------------------------------
    // Test 14: Parameter limit
    // --------------------------------------------------

    std::stringstream oversized(
        "IGRIS_N1_MODEL_V1\n"
        "1\n"
        "LINEAR 1000 1000\n"
    );

    ModelLoadLimits limits;

    limits.max_layers = 10;
    limits.max_parameters = 100;

    suite.check_throws<std::runtime_error>(
        [&] {
            load_model(
                oversized,
                limits
            );
        },
        "Reject model exceeding parameter limit"
    );

    // --------------------------------------------------
    // Test 15: Incomplete checkpoint
    // --------------------------------------------------

    std::stringstream incomplete(
        "IGRIS_N1_MODEL_V1\n"
        "1\n"
        "LINEAR 1 1\n"
        "IGRIS_N1_CHECKPOINT_V1\n"
        "2\n"
    );

    suite.check_throws<std::runtime_error>(
        [&] {
            load_model(incomplete);
        },
        "Reject incomplete parameter checkpoint"
    );

    // --------------------------------------------------
    // Test 16: Invalid inference input
    // --------------------------------------------------

    Tensor invalid_input(
        {1, 3},
        0.0f
    );

    invalid_input[0] =
        std::numeric_limits<float>::quiet_NaN();

    suite.check_throws<std::invalid_argument>(
        [&] {
            predict(
                loaded_model,
                invalid_input
            );
        },
        "Inference rejects NaN input"
    );

    suite.check_throws<std::invalid_argument>(
        [&] {
            predict(
                loaded_model,
                Tensor({1, 2}, 1.0f)
            );
        },
        "Inference rejects incorrect input shape"
    );

    // --------------------------------------------------
    // Test 17: Empty model
    // --------------------------------------------------

    Sequential empty_model;

    std::stringstream empty_stream;

    suite.check_throws<std::runtime_error>(
        [&] {
            save_model(
                empty_stream,
                empty_model
            );
        },
        "Cannot save an empty model"
    );

    // --------------------------------------------------
    // Test 18: Sigmoid architecture round trip
    // --------------------------------------------------

    Sequential sigmoid_model;

    sigmoid_model
        .add_linear(3, 2, 100)
        .add_sigmoid();

    std::stringstream sigmoid_stream;

    sigmoid_stream.imbue(
        std::locale::classic()
    );

    save_model(
        sigmoid_stream,
        sigmoid_model
    );

    Sequential restored_sigmoid =
        load_model(sigmoid_stream);

    const Tensor sigmoid_before =
        predict(
            sigmoid_model,
            input
        );

    const Tensor sigmoid_after =
        predict(
            restored_sigmoid,
            input
        );

    suite.check(
        tensors_equal(
            sigmoid_before,
            sigmoid_after
        ),
        "Sigmoid model survives save and load"
    );

    suite.summary();

    return suite.passed();
}