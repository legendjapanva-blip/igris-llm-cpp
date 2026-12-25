#include "agent/tool_dispatcher.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    void require(bool condition, const char* message)
    {
        if (!condition)
        {
            throw std::runtime_error(message);
        }
    }
}

int main()
{
    try
    {
        const igris::agent::ToolResult unknown =
            igris::agent::dispatch_tool(
                {L"shell.run", {{L"command", L"anything"}}}
            );

        require(!unknown.success, "Unknown tool should be rejected.");

        const igris::agent::ToolResult bad_arguments =
            igris::agent::dispatch_tool(
                {L"windows.list", {{L"extra", L"value"}}}
            );

        require(
            !bad_arguments.success,
            "Unexpected tool arguments should be rejected."
        );

        const igris::agent::ToolResult unknown_app =
            igris::agent::dispatch_tool(
                {L"app.open", {{L"app_id", L"unknown-app"}}}
            );

        require(
            !unknown_app.success,
            "An app outside the allow-list should be rejected."
        );

        const auto unique_part =
            std::chrono::high_resolution_clock::now()
                .time_since_epoch()
                .count();

        const auto root =
            std::filesystem::temp_directory_path() /
            ("igris_tool_dispatcher_test_" +
             std::to_string(unique_part));

        std::filesystem::create_directories(root);

        {
            std::ofstream file(root / "example.txt");
            file << "tool dispatcher test";
        }

        const igris::agent::ToolResult inventory =
            igris::agent::dispatch_tool(
                {
                    L"files.list",
                    {{L"path", root.native()}}
                }
            );

        require(inventory.success, "File inventory tool should succeed.");

        if (inventory.message.find(L"example.txt") ==
            std::wstring::npos)
        {
            throw std::runtime_error(
                "Inventory result should include example.txt."
            );
        }

        std::filesystem::remove_all(root);

        std::cout << "Tool dispatcher tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Tool dispatcher test failed: "
                  << error.what() << '\n';
        return 1;
    }
}