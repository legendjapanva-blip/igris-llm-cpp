#include "system/file_monitor.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
    void print_usage()
    {
        std::wcerr
            << L"Usage:\n"
            << L"  igris_system_monitor inventory <directory>\n"
            << L"  igris_system_monitor watch <directory>\n";
    }
}

int wmain(int argc, wchar_t* argv[])
{
    if (argc != 3)
    {
        print_usage();
        return 2;
    }

    try
    {
        const std::wstring_view command(argv[1]);
        const std::filesystem::path root(argv[2]);

        if (command == L"inventory")
        {
            for (const auto& entry : igris::system::list_files(root))
            {
                std::wcout << entry.path.native() << L"\t"
                           << entry.size_bytes << L" bytes\n";
            }
            return 0;
        }

        if (command == L"watch")
        {
            igris::system::watch_directory(root);
            return 0;
        }

        print_usage();
        return 2;
    }
    catch (const std::exception& error)
    {
        std::cerr << "System monitor error: " << error.what() << '\n';
        return 1;
    }
}
