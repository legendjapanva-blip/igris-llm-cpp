#include "system/system_awareness.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main()
{
    const auto unique_part =
        std::chrono::high_resolution_clock::now()
            .time_since_epoch()
            .count();

    const auto root =
        std::filesystem::temp_directory_path() /
        ("igris_system_awareness_test_" +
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
            throw std::runtime_error(
                "Expected inventory to find one file."
            );
        }

        if (entries.front().path.filename() != "sample.txt")
        {
            throw std::runtime_error(
                "Inventory returned the wrong file."
            );
        }

        if (entries.front().size_bytes != 18)
        {
            throw std::runtime_error(
                "Inventory returned the wrong file size."
            );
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

        if (!missing_directory_rejected)
        {
            throw std::runtime_error(
                "Inventory should reject a missing directory."
            );
        }

        if (igris::system::change_name(
                igris::system::FileChangeKind::created) != L"created")
        {
            throw std::runtime_error(
                "File change names are not mapped correctly."
            );
        }

        // Also exercise window enumeration and ensure it returns safely.
        (void)igris::system::list_visible_windows();

        std::filesystem::remove_all(root);

        std::cout << "System awareness tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);

        std::cerr << "System awareness test failed: "
                  << error.what() << '\n';
        return 1;
    }
}