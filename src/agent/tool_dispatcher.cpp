#include "agent/tool_dispatcher.hpp"
#include "system/system_awareness.hpp"

#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace igris::agent
{
    namespace
    {
        std::wstring widen_ascii(const std::string& text)
        {
            std::wstring result;
            result.reserve(text.size());

            for (const unsigned char character : text)
            {
                result.push_back(static_cast<wchar_t>(character));
            }

            return result;
        }

        ToolResult failure(const std::wstring& message)
        {
            return ToolResult{false, message};
        }

        ToolResult success(const std::wstring& message)
        {
            return ToolResult{true, message};
        }

        bool has_exact_arguments(
            const ToolCall& call,
            std::initializer_list<std::wstring> names
        )
        {
            if (call.arguments.size() != names.size())
            {
                return false;
            }

            for (const auto& name : names)
            {
                if (call.arguments.find(name) == call.arguments.end())
                {
                    return false;
                }
            }

            return true;
        }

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

        std::filesystem::path approved_application_path(
            const std::wstring& app_id
        )
        {
            if (app_id == L"notepad")
            {
                return L"C:\\Windows\\System32\\notepad.exe";
            }

            if (app_id == L"steam")
            {
                const std::filesystem::path candidates[] = {
                    L"C:\\Program Files (x86)\\Steam\\steam.exe",
                    L"C:\\Program Files\\Steam\\steam.exe"
                };

                for (const auto& candidate : candidates)
                {
                    std::error_code error;

                    if (std::filesystem::exists(candidate, error) &&
                        !error)
                    {
                        return candidate;
                    }
                }

                throw std::runtime_error(
                    "Steam was not found in its usual install folders."
                );
            }

            throw std::invalid_argument(
                "Unknown app ID. Allowed IDs: notepad, steam."
            );
        }

        ToolResult list_files_tool(const ToolCall& call)
        {
            if (!has_exact_arguments(call, {L"path"}))
            {
                return failure(
                    L"files.list requires exactly one argument: path."
                );
            }

            const auto entries =
                igris::system::list_files(call.arguments.at(L"path"));

            std::wstringstream output;
            output << L"Files found: " << entries.size() << L'\n';

            for (const auto& entry : entries)
            {
                output
                    << entry.path.native()
                    << L"\t"
                    << entry.size_bytes
                    << L" bytes\n";
            }

            return success(output.str());
        }

        ToolResult list_windows_tool(const ToolCall& call)
        {
            if (!call.arguments.empty())
            {
                return failure(
                    L"windows.list takes no arguments."
                );
            }

            const auto windows =
                igris::system::list_visible_windows();

            std::wstringstream output;
            output << L"Visible windows: " << windows.size() << L'\n';

            for (const auto& window : windows)
            {
                output
                    << L"handle=0x"
                    << std::hex << window.handle << std::dec
                    << L"; pid=" << window.process_id
                    << L"; title=" << window.title
                    << L"; process=" << window.process_path
                    << L'\n';
            }

            return success(output.str());
        }

        ToolResult open_app_tool(const ToolCall& call)
        {
            if (!has_exact_arguments(call, {L"app_id"}))
            {
                return failure(
                    L"app.open requires exactly one argument: app_id."
                );
            }

            const auto path =
                approved_application_path(
                    call.arguments.at(L"app_id")
                );

            igris::system::launch_application(path);

            return success(
                L"Launch request sent for the approved app."
            );
        }

        ToolResult window_action_tool(
            const ToolCall& call,
            igris::system::WindowAction action,
            const std::wstring& action_name
        )
        {
            if (!has_exact_arguments(call, {L"handle"}))
            {
                return failure(
                    L"Window actions require exactly one argument: handle."
                );
            }

            const auto handle =
                parse_handle(call.arguments.at(L"handle"));

            igris::system::control_window(handle, action);

            return success(
                action_name + L" request sent."
            );
        }
    }

    ToolResult dispatch_tool(const ToolCall& call)
    {
        try
        {
            if (call.name == L"files.list")
            {
                return list_files_tool(call);
            }

            if (call.name == L"windows.list")
            {
                return list_windows_tool(call);
            }

            if (call.name == L"app.open")
            {
                return open_app_tool(call);
            }

            if (call.name == L"window.minimize")
            {
                return window_action_tool(
                    call,
                    igris::system::WindowAction::minimize,
                    L"Minimize"
                );
            }

            if (call.name == L"window.restore")
            {
                return window_action_tool(
                    call,
                    igris::system::WindowAction::restore,
                    L"Restore"
                );
            }

            if (call.name == L"window.close")
            {
                return window_action_tool(
                    call,
                    igris::system::WindowAction::close,
                    L"Close"
                );
            }

            return failure(L"Unknown tool name.");
        }
        catch (const std::exception& error)
        {
            return failure(widen_ascii(error.what()));
        }
    }
}