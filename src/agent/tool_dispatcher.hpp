#pragma once

#include <map>
#include <string>

namespace igris::agent
{
    struct ToolCall
    {
        std::wstring name;
        std::map<std::wstring, std::wstring> arguments;
    };

    struct ToolResult
    {
        bool success = false;
        std::wstring message;
    };

    ToolResult dispatch_tool(const ToolCall& call);
}