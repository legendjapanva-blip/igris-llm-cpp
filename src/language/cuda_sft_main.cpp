#include "language/cuda_transformer.hpp"
#include "language/sft_dataset.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    using igris::cuda_backend::CudaVariable;
    using igris::cuda_backend::DeviceTensor;
    using igris::language::CudaTransformer;
    using igris::language::SftExample;
    using igris::language::SftSequence;
    using igris::language::Transformer;
    using igris::language::encode_sft_example;
    using igris::language::load_sft_examples;
    using igris::language::masked_cross_entropy;
    using igris::tokenizer::ByteTokenizer;

    struct LoadedRun
    {
        std::size_t step = 0;
        std::mt19937 random;
        Transformer model;
    };

    std::size_t positive_number(const std::string& text)
    {
        std::size_t value = 0;

        const auto result = std::from_chars(
            text.data(),
            text.data() + text.size(),
            value
        );

        if (result.ec != std::errc{} ||
            result.ptr != text.data() + text.size() ||
            value == 0)
        {
            throw std::invalid_argument(
                "Expected a positive integer: " + text
            );
        }

        return value;
    }

    std::filesystem::path newest_checkpoint(
        const std::filesystem::path& directory
    )
    {
        std::error_code error;

        if (!std::filesystem::is_directory(directory, error) || error)
        {
            return {};
        }

        std::filesystem::path newest_path;
        std::size_t newest_step = 0;

        for (const auto& entry :
             std::filesystem::directory_iterator(directory))
        {
            if (!entry.is_regular_file())
            {
                continue;
            }

            const std::string filename =
                entry.path().filename().string();

            if (filename.size() <= 9 ||
                filename.substr(0, 5) != "step_" ||
                filename.substr(filename.size() - 4) != ".txt")
            {
                continue;
            }

            const std::string digits =
                filename.substr(5, filename.size() - 9);

            std::size_t step = 0;
            const auto parsed = std::from_chars(
                digits.data(),
                digits.data() + digits.size(),
                step
            );

            if (parsed.ec == std::errc{} &&
                parsed.ptr == digits.data() + digits.size() &&
                step > newest_step)
            {
                newest_step = step;
                newest_path = entry.path();
            }
        }

        return newest_path;
    }

    LoadedRun load_run(const std::filesystem::path& path)
    {
        std::ifstream input(path);
        input.imbue(std::locale::classic());

        if (!input)
        {
            throw std::runtime_error(
                "Cannot open checkpoint: " + path.string()
            );
        }

        std::string header;
        std::size_t step = 0;
        std::mt19937 random;

        if (!(input >> header) ||
            header != "IGRIS_LM_RUN_V1" ||
            !(input >> step >> random))
        {
            throw std::runtime_error(
                "Invalid language-model checkpoint."
            );
        }

        Transformer model = Transformer::load(input);
        input >> std::ws;

        if (input.bad() ||
            input.peek() != std::char_traits<char>::eof())
        {
            throw std::runtime_error(
                "Unexpected checkpoint data."
            );
        }

        return LoadedRun{step, random, std::move(model)};
    }

    void save_run(
        const std::filesystem::path& output_directory,
        std::size_t step,
        std::mt19937& random,
        CudaTransformer& gpu_model,
        Transformer& cpu_model
    )
    {
        std::filesystem::create_directories(output_directory);
        gpu_model.copy_to_cpu(cpu_model);

        const auto path =
            output_directory /
            ("step_" + std::to_string(step) + ".txt");

        if (std::filesystem::exists(path))
        {
            throw std::runtime_error(
                "Checkpoint already exists: " + path.string()
            );
        }

        auto temporary = path;
        temporary += ".tmp";

        std::ofstream output(temporary);
        output.imbue(std::locale::classic());

        if (!output)
        {
            throw std::runtime_error(
                "Cannot create SFT checkpoint."
            );
        }

        output << "IGRIS_LM_RUN_V1\n"
               << step << '\n'
               << random << '\n';

        cpu_model.save(output);
        output.close();

        if (!output)
        {
            throw std::runtime_error(
                "SFT checkpoint write failed."
            );
        }

        std::filesystem::rename(temporary, path);

        std::cout << "Checkpoint: " << path.string() << '\n';
    }

    double evaluate(
        CudaTransformer& model,
        const std::vector<SftExample>& examples
    )
    {
        if (examples.empty())
        {
            throw std::runtime_error(
                "Validation dataset contains no examples."
            );
        }

        ByteTokenizer tokenizer;
        double total_loss = 0.0;

        for (const auto& example : examples)
        {
            const SftSequence sequence = encode_sft_example(
                example,
                model.config().context_length,
                tokenizer
            );

            CudaVariable logits = model.forward(sequence.input);
            const auto values = logits.value().to_host();

            const auto loss = masked_cross_entropy(
                values,
                sequence.targets.size(),
                ByteTokenizer::VOCAB_SIZE,
                sequence.targets,
                sequence.supervised
            );

            total_loss += loss.loss;
        }

        return total_loss / static_cast<double>(examples.size());
    }

    double parameter_gradient_l2(CudaTransformer& model)
    {
        double squared_norm = 0.0;

        for (auto* parameter : model.parameters())
        {
            const auto* gradient = parameter->grad();

            if (gradient == nullptr)
            {
                continue;
            }

            for (const float value : gradient->to_host())
            {
                squared_norm +=
                    static_cast<double>(value) *
                    static_cast<double>(value);
            }
        }

        return std::sqrt(squared_norm);
    }

    std::string generate_greedy(
        CudaTransformer& model,
        const std::string& prompt,
        std::size_t maximum_bytes
    )
    {
        ByteTokenizer tokenizer;
        std::vector<igris::tokenizer::TokenId> tokens =
            tokenizer.encode(prompt);

        std::string generated;

        for (std::size_t step = 0; step < maximum_bytes; ++step)
        {
            const std::size_t context =
                model.config().context_length;

            if (tokens.size() > context)
            {
                tokens.erase(
                    tokens.begin(),
                    tokens.end() -
                        static_cast<std::ptrdiff_t>(context)
                );
            }

            CudaVariable logits = model.forward(tokens);
            const auto values = logits.value().to_host();

            const std::size_t offset =
                (logits.value().rows() - 1) *
                ByteTokenizer::VOCAB_SIZE;

            auto next = ByteTokenizer::BYTE_OFFSET;
            float best = values[offset + next];

            for (std::size_t id = next + 1;
                 id < ByteTokenizer::VOCAB_SIZE;
                 ++id)
            {
                if (values[offset + id] > best)
                {
                    best = values[offset + id];
                    next =
                        static_cast<igris::tokenizer::TokenId>(id);
                }
            }

            tokens.push_back(next);

            const std::vector<igris::tokenizer::TokenId> one{next};
            generated += tokenizer.decode(one);
        }

        return generated;
    }

    std::vector<std::string> words_for_score(const std::string& text)
    {
        std::vector<std::string> words;
        std::string current;

        for (const unsigned char byte : text)
        {
            if (std::isalnum(byte) != 0)
            {
                current.push_back(
                    static_cast<char>(std::tolower(byte))
                );
            }
            else if (!current.empty())
            {
                words.push_back(std::move(current));
                current.clear();
            }
        }

        if (!current.empty())
        {
            words.push_back(std::move(current));
        }

        return words;
    }

    double lexical_f1(
        const std::string& generated,
        const std::string& reference
    )
    {
        const auto generated_words = words_for_score(generated);
        const auto reference_words = words_for_score(reference);

        if (generated_words.empty() || reference_words.empty())
        {
            return generated_words.empty() && reference_words.empty()
                ? 1.0
                : 0.0;
        }

        std::unordered_map<std::string, std::size_t> remaining;

        for (const auto& word : reference_words)
        {
            ++remaining[word];
        }

        std::size_t matched = 0;

        for (const auto& word : generated_words)
        {
            auto found = remaining.find(word);

            if (found != remaining.end() && found->second > 0)
            {
                ++matched;
                --found->second;
            }
        }

        const double precision =
            static_cast<double>(matched) /
            static_cast<double>(generated_words.size());

        const double recall =
            static_cast<double>(matched) /
            static_cast<double>(reference_words.size());

        if (precision + recall == 0.0)
        {
            return 0.0;
        }

        return 2.0 * precision * recall / (precision + recall);
    }

    std::string csv_field(const std::string& value)
    {
        std::string result = "\"";

        for (const char character : value)
        {
            if (character == '"')
            {
                result += "\"\"";
            }
            else
            {
                result += character;
            }
        }

        result += '"';
        return result;
    }

    void append_score_csv(
        const std::filesystem::path& output_directory,
        std::size_t step,
        double score,
        const SftExample& example,
        const std::string& generated
    )
    {
        std::filesystem::create_directories(output_directory);

        const auto path = output_directory / "qa_scores.csv";
        const bool needs_header =
            !std::filesystem::exists(path) ||
            std::filesystem::file_size(path) == 0;

        std::ofstream output(path, std::ios::app);

        if (!output)
        {
            throw std::runtime_error(
                "Cannot append QA score log: " + path.string()
            );
        }

        if (needs_header)
        {
            output << "step,score_percent,question,reference,generated\n";
        }

        output << step << ','
               << std::fixed << std::setprecision(2)
               << score * 100.0 << ','
               << csv_field(example.prompt) << ','
               << csv_field(example.response) << ','
               << csv_field(generated) << '\n';

        if (!output)
        {
            throw std::runtime_error(
                "Failed while writing QA score log."
            );
        }
    }

    void show_scored_answer(
        CudaTransformer& model,
        const std::vector<SftExample>& validation,
        std::mt19937& random,
        std::size_t step,
        const std::filesystem::path& output_directory
    )
    {
        std::uniform_int_distribution<std::size_t> choose(
            0,
            validation.size() - 1
        );

        const SftExample& example = validation[choose(random)];

        constexpr std::size_t maximum_answer_bytes = 160;
        const std::string generated = generate_greedy(
            model,
            example.prompt,
            maximum_answer_bytes
        );

        const double score = lexical_f1(generated, example.response);

        std::cout
            << "\n===== QA score at step " << step << " =====\n"
            << "Question:\n" << example.prompt << '\n'
            << "IGRIS answer:\n" << generated << '\n'
            << "Reference answer:\n" << example.response << '\n'
            << "Lexical score: " << std::fixed
            << std::setprecision(1) << score * 100.0
            << " / 100\n"
            << "====================================\n\n";

        append_score_csv(
            output_directory,
            step,
            score,
            example,
            generated
        );
    }

    void train(
        const std::filesystem::path& training_path,
        const std::filesystem::path& validation_path,
        const std::filesystem::path& output_directory,
        const std::filesystem::path& checkpoint_path,
        std::size_t total_steps,
        std::size_t minutes
    )
    {
        const auto training = load_sft_examples(training_path);
        const auto validation = load_sft_examples(validation_path);

        const auto latest_checkpoint =
            newest_checkpoint(output_directory);

        const auto resume_path =
            latest_checkpoint.empty()
                ? checkpoint_path
                : latest_checkpoint;

        if (!latest_checkpoint.empty())
        {
            std::cout
                << "Auto-resuming from: "
                << latest_checkpoint.string()
                << '\n';
        }

        LoadedRun run = load_run(resume_path);
        Transformer cpu_model = std::move(run.model);
        CudaTransformer gpu_model(cpu_model);

        std::size_t completed_steps = run.step;

        if (completed_steps >= total_steps)
        {
            throw std::runtime_error(
                "TOTAL_STEPS must be greater than the checkpoint step."
            );
        }

        ByteTokenizer tokenizer;
        std::uniform_int_distribution<std::size_t> choose_example(
            0,
            training.size() - 1
        );

        std::cout
            << "SFT examples: " << training.size() << '\n'
            << "Validation examples: " << validation.size() << '\n'
            << "Starting step: " << completed_steps << '\n'
            << "Target step: " << total_steps << '\n'
            << "Time limit: " << minutes << " minutes\n"
            << "Initial response-only validation loss: "
            << evaluate(gpu_model, validation) << '\n';

        constexpr float learning_rate = 0.0001f;
        constexpr std::size_t save_interval = 500;
        constexpr std::size_t report_interval = 100;
        constexpr std::size_t scored_answer_interval = 500;

        const auto start = std::chrono::steady_clock::now();
        const auto time_limit = std::chrono::minutes(minutes);

        double recent_loss = 0.0;
        std::size_t recent_count = 0;
        std::size_t last_saved_step = completed_steps;

        while (completed_steps < total_steps)
        {
            if (std::chrono::steady_clock::now() - start >= time_limit)
            {
                std::cout << "SFT time limit reached.\n";
                break;
            }

            const auto& example =
                training[choose_example(run.random)];

            const SftSequence sequence = encode_sft_example(
                example,
                gpu_model.config().context_length,
                tokenizer
            );

            double step_loss = 0.0;

            {
                CudaVariable logits = gpu_model.forward(sequence.input);
                const auto values = logits.value().to_host();

                const auto loss = masked_cross_entropy(
                    values,
                    sequence.targets.size(),
                    ByteTokenizer::VOCAB_SIZE,
                    sequence.targets,
                    sequence.supervised
                );

                step_loss = loss.loss;

                logits.backward(
                    DeviceTensor::from_host(
                        loss.gradient,
                        sequence.targets.size(),
                        ByteTokenizer::VOCAB_SIZE
                    )
                );
            }

            const std::size_t next_step = completed_steps + 1;
            double gradient_l2 = 0.0;

            if (next_step % report_interval == 0)
            {
                gradient_l2 = parameter_gradient_l2(gpu_model);
            }

            gpu_model.sgd_step(learning_rate);
            ++completed_steps;
            recent_loss += step_loss;
            ++recent_count;

            if (completed_steps % report_interval == 0)
            {
                std::cout
                    << "Step " << completed_steps
                    << " | response loss "
                    << recent_loss /
                        static_cast<double>(recent_count)
                    << " | parameter gradient L2 "
                    << gradient_l2 << '\n';

                recent_loss = 0.0;
                recent_count = 0;
            }

            if (completed_steps % save_interval == 0)
            {
                std::cout
                    << "Response-only validation loss: "
                    << evaluate(gpu_model, validation)
                    << '\n';

                save_run(
                    output_directory,
                    completed_steps,
                    run.random,
                    gpu_model,
                    cpu_model
                );
                last_saved_step = completed_steps;
            }

            if (completed_steps % scored_answer_interval == 0)
            {
                show_scored_answer(
                    gpu_model,
                    validation,
                    run.random,
                    completed_steps,
                    output_directory
                );
            }
        }

        std::cout
            << "Final response-only validation loss: "
            << evaluate(gpu_model, validation)
            << '\n';

        if (last_saved_step != completed_steps)
        {
            save_run(
                output_directory,
                completed_steps,
                run.random,
                gpu_model,
                cpu_model
            );
        }

        std::cout
            << "Score log: "
            << (output_directory / "qa_scores.csv").string()
            << '\n'
            << "SFT completed at step "
            << completed_steps << '\n';
    }
}

int main(int argc, char* argv[])
{
    try
    {
        if (argc != 8 || std::string(argv[1]) != "train")
        {
            std::cout
                << "Usage:\n"
                << "igris_lm_cuda_sft train TRAIN.tsv VALID.tsv "
                << "OUTPUT_DIR CHECKPOINT TOTAL_STEPS MINUTES\n";
            return 1;
        }

        train(
            argv[2],
            argv[3],
            argv[4],
            argv[5],
            positive_number(argv[6]),
            positive_number(argv[7])
        );

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "IGRIS SFT error: "
                  << error.what() << '\n';
        return 1;
    }
}