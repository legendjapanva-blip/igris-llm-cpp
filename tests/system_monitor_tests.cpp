#include "system/file_monitor.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

int main()
{
    const auto unique_part =
        std::chrono::high_resolution_clock::now()
            .time_since_epoch()
            .count();

    const auto root =
        std::filesystem::temp_directory_path() /
        ("igris_system_monitor_test_" +
         std::to_string(unique_part));

    try
    {
        std::filesystem::create_directories(root / "nested");

        {
            std::ofstream file(root / "nested" / "sample.txt");
            file << "IGRIS monitor test";
        }

        const auto entries = igris::system::list_files(root);

        if (entries.size() != 1)
        {
            std::cerr << "Expected inventory to find exactly one file.\n";
            std::filesystem::remove_all(root);
            return 1;
        }

        if (entries.front().path.filename() != "sample.txt")
        {
            std::cerr << "Inventory returned the wrong file.\n";
            std::filesystem::remove_all(root);
            return 1;
        }

        if (entries.front().size_bytes != 18)
        {
            std::cerr << "Inventory returned the wrong file size.\n";
            std::filesystem::remove_all(root);
            return 1;
        }

        bool missing_directory_rejected = false;

        try
        {
            (void)igris::system::list_files(
                root / "does_not_exist"
            );
        }
        catch (const std::runtime_error&)
        {
            missing_directory_rejected = true;
        }

        std::filesystem::remove_all(root);

        if (!missing_directory_rejected)
        {
            std::cerr
                << "Inventory should reject a missing directory.\n";
            return 1;
        }

        std::cout << "System monitor tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);

        std::cerr << "System monitor test failed: "
                  << error.what() << '\n';
        return 1;
    }
}