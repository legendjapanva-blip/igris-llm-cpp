#include "language/transformer.hpp"

#include "tokenizer/byte_tokenizer.hpp"
#include "training/sgd.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using igris::language::Transformer;
using igris::tokenizer::ByteTokenizer;
using igris::tokenizer::TokenId;
using igris::training::SGD;

std::size_t positive_number(const std::string& text) {
    std::size_t result = 0;

    const auto parsed = std::from_chars(
        text.data(),
        text.data() + text.size(),
        result
    );

    if (parsed.ec != std::errc{} ||
        parsed.ptr != text.data() + text.size() ||
        result == 0) {

        throw std::invalid_argument(
            "Expected a positive integer: " + text
        );
    }

    return result;
}

class TextCorpus {
public:
    explicit TextCorpus(
        const std::filesystem::path& path
    )
        : file_(path, std::ios::binary) {
        if (!file_) {
            throw std::runtime_error(
                "Cannot open corpus: " + path.string()
            );
        }

        file_.seekg(0, std::ios::end);

        const auto end = file_.tellg();

        if (end < std::streampos(0)) {
            throw std::runtime_error(
                "Cannot determine corpus size."
            );
        }

        size_ = static_cast<std::streamoff>(end);
    }

    std::vector<TokenId> sample(
        std::size_t length,
        std::mt19937& generator
    ) {
        if (length == 0 ||
            size_ < static_cast<std::streamoff>(length)) {
            throw std::runtime_error(
                "Corpus is shorter than the training window."
            );
        }

        const auto last_offset =
            size_ - static_cast<std::streamoff>(length);

        std::uniform_int_distribution<std::streamoff> offset(
            0,
            last_offset
        );

        file_.clear();

        file_.seekg(
            offset(generator),
            std::ios::beg
        );

        std::string bytes(length, '\0');

        file_.read(
            bytes.data(),
            static_cast<std::streamsize>(length)
        );

        if (!file_) {
            throw std::runtime_error(
                "Failed to read a corpus window."
            );
        }

        return tokenizer_.encode(bytes);
    }

private:
    std::ifstream file_;
    std::streamoff size_ = 0;

    ByteTokenizer tokenizer_;
};

struct RunState {
    std::size_t step = 0;
    std::mt19937 generator{42};
    Transformer model{};
};

void save_run(
    const std::filesystem::path& path,
    RunState& state
) {
    if (std::filesystem::exists(path)) {
        throw std::runtime_error(
            "Checkpoint already exists: " + path.string()
        );
    }

    auto temporary = path;
    temporary += ".tmp";

    if (std::filesystem::exists(temporary)) {
        throw std::runtime_error(
            "Temporary checkpoint already exists: " +
            temporary.string()
        );
    }

    std::ofstream output(temporary);
    output.imbue(std::locale::classic());

    if (!output) {
        throw std::runtime_error(
            "Cannot open checkpoint output."
        );
    }

    output << "IGRIS_LM_RUN_V1\n"
           << state.step << '\n'
           << state.generator << '\n';

    state.model.save(output);

    output.close();

    if (!output) {
        throw std::runtime_error(
            "Checkpoint write failed."
        );
    }

    std::filesystem::rename(
        temporary,
        path
    );
}

RunState load_run(
    const std::filesystem::path& path
) {
    std::ifstream input(path);
    input.imbue(std::locale::classic());

    if (!input) {
        throw std::runtime_error(
            "Cannot open checkpoint: " + path.string()
        );
    }

    std::string header;
    std::size_t step = 0;
    std::mt19937 generator;

    if (!(input >> header) ||
        header != "IGRIS_LM_RUN_V1" ||
        !(input >> step >> generator)) {

        throw std::runtime_error(
            "Invalid training checkpoint."
        );
    }

    Transformer model = Transformer::load(input);

    input >> std::ws;

    if (input.bad() ||
        input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error(
            "Unexpected checkpoint data."
        );
    }

    return RunState{
        step,
        generator,
        std::move(model)
    };
}

float window_loss(
    Transformer& model,
    const std::vector<TokenId>& window,
    bool backward
) {
    if (window.size() < 2) {
        throw std::invalid_argument(
            "A training window requires at least two tokens."
        );
    }

    const std::size_t length = window.size() - 1;

    const std::span<const TokenId> inputs(
        window.data(),
        length
    );

    const std::span<const TokenId> targets(
        window.data() + 1,
        length
    );

    auto logits = model.forward(inputs);

    auto loss = logits.cross_entropy(targets);

    const float value = loss.data()[0];

    if (!std::isfinite(value)) {
        throw std::runtime_error(
            "Non-finite language-model loss."
        );
    }

    if (backward) {
        loss.backward();
    }

    return value;
}

double clip_gradients(
    const std::vector<igris::engine::Variable*>& parameters,
    double maximum_norm
) {
    double squared_norm = 0.0;

    for (const auto* parameter : parameters) {
        const auto& gradient = parameter->grad();

        for (std::size_t i = 0; i < gradient.size(); ++i) {
            const double g = gradient[i];

            if (!std::isfinite(g)) {
                throw std::runtime_error(
                    "Non-finite gradient."
                );
            }

            squared_norm += g * g;
        }
    }

    const double norm = std::sqrt(squared_norm);

    if (!std::isfinite(norm)) {
        throw std::runtime_error(
            "Gradient norm exceeded numeric range."
        );
    }

    if (norm > maximum_norm) {
        const float scale = static_cast<float>(
            maximum_norm / norm
        );

        for (auto* parameter : parameters) {
            parameter->scale_grad(scale);
        }
    }

    return norm;
}

double validate(
    Transformer& model,
    TextCorpus& corpus
) {
    std::mt19937 generator(12345);

    const std::size_t length =
        model.config().context_length + 1;

    constexpr std::size_t samples = 8;

    double total = 0.0;

    for (std::size_t i = 0; i < samples; ++i) {
        const auto window = corpus.sample(
            length,
            generator
        );

        total += window_loss(
            model,
            window,
            false
        );
    }

    return total / static_cast<double>(samples);
}

void train(
    const std::filesystem::path& training_path,
    const std::filesystem::path& validation_path,
    const std::filesystem::path& output_directory,
    std::size_t total_steps,
    std::size_t minutes,
    const std::filesystem::path& resume_path
) {
    TextCorpus training_corpus(training_path);
    TextCorpus validation_corpus(validation_path);

    RunState state =
        resume_path.empty()
            ? RunState{}
            : load_run(resume_path);

    if (state.step >= total_steps) {
        std::cout
            << "Checkpoint already reached the requested step.\n";
        return;
    }

    std::filesystem::create_directories(
        output_directory
    );

    auto parameters = state.model.parameters();

    constexpr float learning_rate = 0.003f;

    SGD optimizer(
        parameters,
        learning_rate
    );

    const std::size_t length =
        state.model.config().context_length + 1;

    const auto started =
        std::chrono::steady_clock::now();

    const double initial_validation =
        validate(state.model, validation_corpus);

    std::cout
        << "Starting step: " << state.step << '\n'
        << "Context length: " << length - 1 << '\n'
        << "Initial validation loss: "
        << initial_validation << '\n';

    std::size_t last_saved = state.step;

    while (state.step < total_steps) {
        const double elapsed_minutes =
            std::chrono::duration<double, std::ratio<60>>(
                std::chrono::steady_clock::now() - started
            ).count();

        if (elapsed_minutes >= static_cast<double>(minutes)) {
            std::cout << "Time limit reached.\n";
            break;
        }

        const auto window = training_corpus.sample(
            length,
            state.generator
        );

        const float loss = window_loss(
            state.model,
            window,
            true
        );

        const double gradient_norm =
            clip_gradients(parameters, 1.0);

        optimizer.step();

        ++state.step;

        if (state.step % 10 == 0) {
            std::cout
                << "Step " << state.step
                << " | loss " << loss
                << " | gradient norm " << gradient_norm
                << '\n';
        }

        if (state.step % 100 == 0) {
            const double validation_loss =
                validate(
                    state.model,
                    validation_corpus
                );

            const auto path =
                output_directory /
                (
                    "step_" +
                    std::to_string(state.step) +
                    ".txt"
                );

            save_run(path, state);
            last_saved = state.step;

            std::cout
                << "Validation loss: "
                << validation_loss << '\n'
                << "Checkpoint: "
                << path.string() << '\n';
        }
    }

    if (state.step != last_saved) {
        const auto path =
            output_directory /
            (
                "step_" +
                std::to_string(state.step) +
                ".txt"
            );

        save_run(path, state);

        std::cout
            << "Final checkpoint: "
            << path.string() << '\n';
    }

    std::cout
        << "Final validation loss: "
        << validate(state.model, validation_corpus)
        << '\n'
        << "Training completed at step "
        << state.step << '\n';
}

void generate(
    const std::filesystem::path& checkpoint,
    const std::string& prompt,
    std::size_t count
) {
    RunState state = load_run(checkpoint);

    ByteTokenizer tokenizer;

    igris::tokenizer::EncodeOptions options;
    options.add_bos = true;

    std::vector<TokenId> tokens =
        tokenizer.encode(prompt, options);

    std::mt19937 generator(9876);

    constexpr double temperature = 0.8;

    const std::size_t context =
        state.model.config().context_length;

    std::cout << prompt;

    for (std::size_t step = 0; step < count; ++step) {
        const std::size_t length =
            std::min(context, tokens.size());

        const std::span<const TokenId> input(
            tokens.data() + tokens.size() - length,
            length
        );

        const auto logits = state.model.forward(input);

        const auto& data = logits.data();

        const std::size_t vocab =
            ByteTokenizer::VOCAB_SIZE;

        const std::size_t offset =
            (length - 1) * vocab;

        double maximum =
            data[offset + ByteTokenizer::BYTE_OFFSET];

        for (std::size_t id = ByteTokenizer::BYTE_OFFSET;
             id < vocab;
             ++id) {

            const double value = data[offset + id];

            if (!std::isfinite(value)) {
                throw std::runtime_error(
                    "Non-finite generation logits."
                );
            }

            maximum = std::max(maximum, value);
        }

        std::vector<double> weights;
        weights.reserve(256);

        for (std::size_t id = ByteTokenizer::BYTE_OFFSET;
             id < vocab;
             ++id) {

            weights.push_back(
                std::exp(
                    (data[offset + id] - maximum) /
                    temperature
                )
            );
        }

        std::discrete_distribution<std::size_t> sample(
            weights.begin(),
            weights.end()
        );

        const TokenId next =
            static_cast<TokenId>(
                sample(generator) +
                ByteTokenizer::BYTE_OFFSET
            );

        tokens.push_back(next);

        const std::vector<TokenId> single{next};

        std::cout << tokenizer.decode(single);

        // Keep only the context required for generation.
        if (tokens.size() > context) {
            tokens.erase(
                tokens.begin(),
                tokens.end() -
                    static_cast<std::ptrdiff_t>(context)
            );
        }
    }

    std::cout << '\n';
}

void usage() {
    std::cout
        << "Training\n"
        << "  igris_lm train TRAIN VALID OUTPUT "
        << "TOTAL_STEPS MINUTES [RESUME]\n\n"
        << "Generation\n"
        << "  igris_lm generate CHECKPOINT PROMPT COUNT\n";
}

}

int main(int argc, char* argv[]) {
    try {
        if (argc < 2) {
            usage();
            return 1;
        }

        const std::string command = argv[1];

        if (command == "train" &&
            (argc == 7 || argc == 8)) {

            train(
                argv[2],
                argv[3],
                argv[4],
                positive_number(argv[5]),
                positive_number(argv[6]),
                argc == 8
                    ? std::filesystem::path(argv[7])
                    : std::filesystem::path{}
            );

            return 0;
        }

        if (command == "generate" && argc == 5) {
            generate(
                argv[2],
                argv[3],
                positive_number(argv[4])
            );

            return 0;
        }

        usage();
        return 1;

    } catch (const std::exception& error) {
        std::cerr
            << "IGRIS-LM error: "
            << error.what() << '\n';

        return 1;
    }
}