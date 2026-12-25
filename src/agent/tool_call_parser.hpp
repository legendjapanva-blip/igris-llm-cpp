#pragma once

#include "agent/tool_dispatcher.hpp"

#include <string_view>

namespace igris::agent
{
    ToolCall parse_tool_call_json(std::string_view json);
}