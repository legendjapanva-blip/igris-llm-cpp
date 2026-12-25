#include "agent/tool_call_parser.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
    void expect_rejected(
        const std::string& json,
        const char* message
    )
    {
        try
        {
            (void)igris::agent::parse_tool_call_json(json);
        }
        catch (const std::exception&)
        {
            return;
        }

        throw std::runtime_error(message);
    }
}

int main()
{
    try
    {
        const auto call =
            igris::agent::parse_tool_call_json(
                R"({"tool":"app.open","arguments":{"app_id":"steam"}})"
            );

        if (call.name != L"app.open" ||
            call.arguments.at(L"app_id") != L"steam")
        {
            throw std::runtime_error(
                "Parsed tool call has incorrect fields."
            );
        }

        const auto path_call =
            igris::agent::parse_tool_call_json(
                R"({"tool":"files.list","arguments":{"path":"C:\\IGRIS-N1\\data"}})"
            );

        if (path_call.arguments.at(L"path") !=
            L"C:\\IGRIS-N1\\data")
        {
            throw std::runtime_error(
                "Escaped Windows path parsed incorrectly."
            );
        }

        const auto unicode_call =
            igris::agent::parse_tool_call_json(
                R"({"tool":"windows.list","arguments":{"label":"\uD83D\uDE00"}})"
            );

        if (unicode_call.arguments.at(L"label") != L"\U0001F600")
        {
            throw std::runtime_error(
                "Unicode surrogate pair parsed incorrectly."
            );
        }

        expect_rejected(
            R"({"tool":"x","tool":"y","arguments":{}})",
            "Duplicate tool field should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{"a":"1","a":"2"}})",
            "Duplicate argument should be rejected."
        );

        expect_rejected(
            R"({"arguments":{}})",
            "Missing tool field should be rejected."
        );

        expect_rejected(
            R"({"tool":"","arguments":{}})",
            "Empty tool name should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{"a":"1",}})",
            "Trailing comma should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{"a":"unterminated}})",
            "Unterminated string should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{"a":42}})",
            "Non-string argument should be rejected by this tool schema."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{},"extra":1})",
            "Unexpected top-level field should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{}} trailing)",
            "Trailing text should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{"a":"\uD800"}})",
            "Unpaired high surrogate should be rejected."
        );

        expect_rejected(
            R"({"tool":"x","arguments":{"a":"\uDC00"}})",
            "Unpaired low surrogate should be rejected."
        );

        expect_rejected(
            "   \t\r\n",
            "Whitespace-only input should be rejected."
        );

        std::string invalid_utf8 =
            R"({"tool":"x","arguments":{"a":")";
        invalid_utf8.push_back(static_cast<char>(0xc3));
        invalid_utf8 += R"("}})";

        expect_rejected(
            invalid_utf8,
            "Invalid UTF-8 should be rejected."
        );

        std::cout << "Tool-call parser tests passed.\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Tool-call parser test failed: "
                  << error.what() << '\n';
        return 1;
    }
}