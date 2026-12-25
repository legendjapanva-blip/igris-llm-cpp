#include "training/training_config.hpp"

#include "training/dataloader.hpp"
#include "training/sgd.hpp"
#include "training/trainer.hpp"

#include <charconv>
#include <cmath>
#include <istream>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace igris::training {

namespace {

// Read one required token.
std::string read_token(
    std::istream& input
) {
    std::string token;

    if (!(input >> token)) {
        throw std::runtime_error(
            "Incomplete training configuration."
        );
    }

    return token;
}

// Parse a numeric token without accepting extra characters.
template <typename Number>
Number parse_number(
    const std::string& token
) {
    Number value{};

    const char* begin = token.data();
    const char* end = begin + token.size();

    const auto result = std::from_chars(
        begin,
        end,
        value
    );

    if (result.ec != std::errc{} ||
        result.ptr != end) {
        throw std::runtime_error(
            "Invalid numeric configuration value: " +
            token
        );
    }

    return value;
}

template <typename Number>
Number read_number(
    std::istream& input
) {
    return parse_number<Number>(
        read_token(input)
    );
}

bool read_boolean(
    std::istream& input
) {
    const std::string token =
        read_token(input);

    if (token == "0") {
        return false;
    }

    if (token == "1") {
        return true;
    }

    throw std::runtime_error(
        "Boolean configuration values must be 0 or 1."
    );
}

}

// --------------------------------------------------
// Configuration validation
// --------------------------------------------------

void validate_training_config(
    const TrainingConfig& config
) {
    if (config.epochs == 0) {
        throw std::invalid_argument(
            "Epoch count must be greater than zero."
        );
    }

    if (config.batch_size == 0) {
        throw std::invalid_argument(
            "Batch size must be greater than zero."
        );
    }

    if (!std::isfinite(config.learning_rate) ||
        config.learning_rate <= 0.0f) {
        throw std::invalid_argument(
            "Learning rate must be finite and positive."
        );
    }

    if (config.early_stopping.patience == 0) {
        throw std::invalid_argument(
            "Early stopping patience must be positive."
        );
    }

    if (!std::isfinite(
            config.early_stopping.min_delta
        ) ||
        config.early_stopping.min_delta < 0.0) {
        throw std::invalid_argument(
            "Minimum improvement must be finite and non-negative."
        );
    }
}

// --------------------------------------------------
// Configuration serialization
// --------------------------------------------------

void save_training_config(
    std::ostream& output,
    const TrainingConfig& config
) {
    validate_training_config(config);

    std::ostringstream buffer;

    buffer.imbue(
        std::locale::classic()
    );

    buffer
        << "IGRIS_N1_TRAINING_CONFIG_V1\n";

    buffer
        << "epochs "
        << config.epochs
        << '\n';

    buffer
        << "batch_size "
        << config.batch_size
        << '\n';

    // Use enough digits for both float and double
    // values to survive a text round trip.
    buffer.precision(
        std::numeric_limits<double>::max_digits10
    );

    buffer
        << "learning_rate "
        << config.learning_rate
        << '\n';

    buffer
        << "shuffle "
        << (config.shuffle ? 1 : 0)
        << '\n';

    buffer
        << "seed "
        << config.seed
        << '\n';

    buffer
        << "patience "
        << config.early_stopping.patience
        << '\n';

    buffer
        << "min_delta "
        << config.early_stopping.min_delta
        << '\n';

    buffer
        << "restore_best "
        << (
            config.early_stopping.restore_best
                ? 1
                : 0
        )
        << '\n';

    if (!buffer) {
        throw std::runtime_error(
            "Failed to format training configuration."
        );
    }

    output << buffer.str();

    if (!output) {
        throw std::runtime_error(
            "Failed to write training configuration."
        );
    }
}

// --------------------------------------------------
// Configuration deserialization
// --------------------------------------------------

TrainingConfig load_training_config(
    std::istream& input
) {
    const std::string version =
        read_token(input);

    if (version !=
        "IGRIS_N1_TRAINING_CONFIG_V1") {
        throw std::runtime_error(
            "Invalid training configuration header."
        );
    }

    TrainingConfig config;

    // Fields are stored in a fixed order.
    if (read_token(input) != "epochs") {
        throw std::runtime_error(
            "Expected epochs field."
        );
    }

    config.epochs =
        read_number<std::size_t>(input);

    if (read_token(input) != "batch_size") {
        throw std::runtime_error(
            "Expected batch_size field."
        );
    }

    config.batch_size =
        read_number<std::size_t>(input);

    if (read_token(input) != "learning_rate") {
        throw std::runtime_error(
            "Expected learning_rate field."
        );
    }

    config.learning_rate =
        read_number<float>(input);

    if (read_token(input) != "shuffle") {
        throw std::runtime_error(
            "Expected shuffle field."
        );
    }

    config.shuffle =
        read_boolean(input);

    if (read_token(input) != "seed") {
        throw std::runtime_error(
            "Expected seed field."
        );
    }

    config.seed =
        read_number<unsigned int>(input);

    if (read_token(input) != "patience") {
        throw std::runtime_error(
            "Expected patience field."
        );
    }

    config.early_stopping.patience =
        read_number<std::size_t>(input);

    if (read_token(input) != "min_delta") {
        throw std::runtime_error(
            "Expected min_delta field."
        );
    }

    config.early_stopping.min_delta =
        read_number<double>(input);

    if (read_token(input) != "restore_best") {
        throw std::runtime_error(
            "Expected restore_best field."
        );
    }

    config.early_stopping.restore_best =
        read_boolean(input);

    // Reject extra fields and unexpected trailing data.
    std::string extra;

    if (input >> extra) {
        throw std::runtime_error(
            "Unexpected trailing configuration data."
        );
    }

    if (input.bad()) {
        throw std::runtime_error(
            "Failed to read training configuration."
        );
    }

    validate_training_config(config);

    return config;
}

// --------------------------------------------------
// Configured training
// --------------------------------------------------

TrainingReport train_configured(
    igris::model::Sequential& model,
    const Dataset& training_dataset,
    const Dataset& validation_dataset,
    const TrainingConfig& config
) {
    validate_training_config(config);

    if (training_dataset.empty()) {
        throw std::invalid_argument(
            "Training dataset cannot be empty."
        );
    }

    if (validation_dataset.empty()) {
        throw std::invalid_argument(
            "Validation dataset cannot be empty."
        );
    }

    // The loader uses the configured seed for shuffling.
    DataLoader loader(
        training_dataset,
        config.batch_size,
        config.shuffle,
        config.seed
    );

    // Obtain pointers to the existing model parameters.
    SGD optimizer(
        model.parameters(),
        config.learning_rate
    );

    // The trainer and optimizer refer to the same model.
    Trainer trainer(
        model,
        optimizer
    );

    TrainingIntelligenceConfig intelligence_config;

    intelligence_config.epochs =
        config.epochs;

    intelligence_config.early_stopping =
        config.early_stopping;

    return train_with_validation(
        trainer,
        model,
        loader,
        validation_dataset,
        intelligence_config
    );
}

}