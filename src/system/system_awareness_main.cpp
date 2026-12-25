#include "system/system_awareness.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>


namespace
{
    std::uintptr_t parse_handle(const std::wstring& text)
    {
        std::size_t parsed = 0;
        const unsigned long long value =
            std::stoull(text, &parsed, 0);

        if (parsed != text.size() ||
            value > std::numeric_limits<std::uintptr_t>::max())
        {
            throw std::invalid_argument(
                "Invalid window handle."
            );
        }

        return static_cast<std::uintptr_t>(value);
    }

    void print_usage()
    {
        std::wcerr
            << L"Usage:\n"
            << L"  igris_system_monitor inventory <folder>\n"
            << L"  igris_system_monitor watch <folder> <event-log.jsonl>\n"
            << L"  igris_system_monitor windows\n"
            << L"  igris_system_monitor launch <application-path>\n"
            << L"  igris_system_monitor minimize <window-handle>\n"
            << L"  igris_system_monitor restore <window-handle>\n"
            << L"  igris_system_monitor close <window-handle>\n";
    }
}

int wmain(int argc, wchar_t* argv[])
{
    if (argc < 2)
    {
        print_usage();
        return 2;
    }

    try
    {
        const std::wstring command = argv[1];

        if (command == L"inventory" && argc == 3)
        {
            const auto entries =
                igris::system::list_files(argv[2]);

            std::wcout
                << L"Files found: " << entries.size() << L"\n\n";

            for (const auto& entry : entries)
            {
                std::wcout
                    << entry.path.native()
                    << L"\t"
                    << entry.size_bytes
                    << L" bytes\n";
            }

            return 0;
        }

        if (command == L"watch" && argc == 4)
        {
            igris::system::watch_directory(argv[2], argv[3]);
            return 0;
        }

        if (command == L"windows" && argc == 2)
        {
            const auto windows =
                igris::system::list_visible_windows();

            for (const auto& window : windows)
            {
                std::wcout
                    << L"Handle: 0x"
                    << std::hex << window.handle << std::dec
                    << L"\nPID: " << window.process_id
                    << L"\nTitle: " << window.title
                    << L"\nProcess: " << window.process_path
                    << L"\n\n";
            }

            std::wcout
                << L"Visible windows: " << windows.size() << L'\n';

            return 0;
        }

        if (command == L"launch" && argc == 3)
        {
            igris::system::launch_application(argv[2]);
            std::wcout << L"Launch request sent.\n";
            return 0;
        }

        if ((command == L"minimize" ||
             command == L"restore" ||
             command == L"close") &&
            argc == 3)
        {
            const auto handle = parse_handle(argv[2]);

            if (command == L"minimize")
            {
                igris::system::control_window(
                    handle,
                    igris::system::WindowAction::minimize
                );
            }
            else if (command == L"restore")
            {
                igris::system::control_window(
                    handle,
                    igris::system::WindowAction::restore
                );
            }
            else
            {
                igris::system::control_window(
                    handle,
                    igris::system::WindowAction::close
                );
            }

            std::wcout << L"Window action sent.\n";
            return 0;
        }

        print_usage();
        return 2;
    }
    catch (const std::exception& error)
    {
        std::cerr << "IGRIS system awareness error: "
                  << error.what() << '\n';
        return 1;
    }
}