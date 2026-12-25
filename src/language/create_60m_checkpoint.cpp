#include "language/transformer.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <locale>
#include <random>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[])
{
    try
    {
        if (argc != 2)
        {
            std::cerr
                << "Usage: igris_create_60m_checkpoint "
                << "OUTPUT_CHECKPOINT\n";
            return 1;
        }

        const std::filesystem::path output_path = argv[1];

        if (std::filesystem::exists(output_path))
        {
            throw std::runtime_error(
                "Checkpoint already exists: " +
                output_path.string()
            );
        }

        igris::language::TransformerConfig config;
        config.context_length = 512;
        config.model_dimension = 640;
        config.heads = 10;
        config.hidden_dimension = 2560;
        config.layers = 12;
        config.seed = 42;

        igris::language::Transformer model(config);

        std::size_t parameter_count = 0;

        for (const auto* parameter : model.parameters())
        {
            parameter_count += parameter->data().size();
        }

        constexpr std::size_t expected_parameter_count =
            59641600;

        if (parameter_count != expected_parameter_count)
        {
            throw std::runtime_error(
                "Unexpected parameter count: " +
                std::to_string(parameter_count)
            );
        }

        std::filesystem::create_directories(
            output_path.parent_path()
        );

        auto temporary_path = output_path;
        temporary_path += ".tmp";

        if (std::filesystem::exists(temporary_path))
        {
            throw std::runtime_error(
                "Temporary checkpoint already exists: " +
                temporary_path.string()
            );
        }

        std::mt19937 random(config.seed);

        std::ofstream output(temporary_path);
        output.imbue(std::locale::classic());

        if (!output)
        {
            throw std::runtime_error(
                "Cannot create checkpoint: " +
                temporary_path.string()
            );
        }

        output << "IGRIS_LM_RUN_V1\n"
               << 0 << '\n'
               << random << '\n';

        model.save(output);
        output.close();

        if (!output)
        {
            throw std::runtime_error(
                "Checkpoint write failed."
            );
        }

        std::filesystem::rename(temporary_path, output_path);

        std::cout
            << "Model configuration:\n"
            << "  Context length: " << config.context_length << '\n'
            << "  Width: " << config.model_dimension << '\n'
            << "  Attention heads: " << config.heads << '\n'
            << "  FFN width: " << config.hidden_dimension << '\n'
            << "  Layers: " << config.layers << '\n'
            << "  Parameters: " << parameter_count << '\n'
            << "Checkpoint: " << output_path.string() << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << "Checkpoint initialization error: "
                  << error.what() << '\n';
        return 1;
    }

    return 0;
}