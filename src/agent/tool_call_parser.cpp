#include "agent/tool_call_parser.hpp"

#ifndef _WIN32
#error "The IGRIS tool-call parser currently targets Windows."
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace igris::agent
{
    namespace
    {
        class Parser
        {
        public:
            explicit Parser(std::string_view text)
                : text_(text)
            {
            }

            ToolCall parse()
            {
                ToolCall result;
                bool has_tool = false;
                bool has_arguments = false;

                expect('{');

                while (!consume('}'))
                {
                    const std::string key = parse_string();
                    expect(':');

                    if (key == "tool")
                    {
                        if (has_tool)
                        {
                            throw std::runtime_error(
                                "Duplicate tool field."
                            );
                        }

                        result.name = to_wide(parse_string());
                        has_tool = true;
                    }
                    else if (key == "arguments")
                    {
                        if (has_arguments)
                        {
                            throw std::runtime_error(
                                "Duplicate arguments field."
                            );
                        }

                        result.arguments = parse_arguments();
                        has_arguments = true;
                    }
                    else
                    {
                        throw std::runtime_error(
                            "Unexpected tool-call field."
                        );
                    }

                    if (consume('}'))
                    {
                        break;
                    }

                    expect(',');
                }

                skip_space();

                if (position_ != text_.size())
                {
                    throw std::runtime_error(
                        "Extra text after tool-call JSON."
                    );
                }

                if (!has_tool || !has_arguments || result.name.empty())
                {
                    throw std::runtime_error(
                        "Tool-call JSON needs a nonempty tool and arguments."
                    );
                }

                return result;
            }

        private:
            std::string_view text_;
            std::size_t position_ = 0;

            void skip_space()
            {
                while (position_ < text_.size() &&
                       (text_[position_] == ' ' ||
                        text_[position_] == '\t' ||
                        text_[position_] == '\r' ||
                        text_[position_] == '\n'))
                {
                    ++position_;
                }
            }

            bool consume(char expected)
            {
                skip_space();

                if (position_ < text_.size() &&
                    text_[position_] == expected)
                {
                    ++position_;
                    return true;
                }

                return false;
            }

            void expect(char expected)
            {
                if (!consume(expected))
                {
                    throw std::runtime_error(
                        "Malformed tool-call JSON."
                    );
                }
            }

            std::uint32_t parse_hex4()
            {
                if (position_ + 4 > text_.size())
                {
                    throw std::runtime_error(
                        "Incomplete Unicode escape."
                    );
                }

                std::uint32_t value = 0;

                for (int i = 0; i < 4; ++i)
                {
                    const char digit = text_[position_++];
                    value <<= 4;

                    if (digit >= '0' && digit <= '9')
                    {
                        value |=
                            static_cast<std::uint32_t>(digit - '0');
                    }
                    else if (digit >= 'a' && digit <= 'f')
                    {
                        value |=
                            static_cast<std::uint32_t>(digit - 'a' + 10);
                    }
                    else if (digit >= 'A' && digit <= 'F')
                    {
                        value |=
                            static_cast<std::uint32_t>(digit - 'A' + 10);
                    }
                    else
                    {
                        throw std::runtime_error(
                            "Invalid Unicode escape."
                        );
                    }
                }

                return value;
            }

            static void append_utf8(
                std::string& output,
                std::uint32_t codepoint
            )
            {
                if (codepoint <= 0x7f)
                {
                    output.push_back(
                        static_cast<char>(codepoint)
                    );
                }
                else if (codepoint <= 0x7ff)
                {
                    output.push_back(
                        static_cast<char>(0xc0 | (codepoint >> 6))
                    );
                    output.push_back(
                        static_cast<char>(0x80 | (codepoint & 0x3f))
                    );
                }
                else if (codepoint <= 0xffff)
                {
                    output.push_back(
                        static_cast<char>(0xe0 | (codepoint >> 12))
                    );
                    output.push_back(
                        static_cast<char>(
                            0x80 | ((codepoint >> 6) & 0x3f)
                        )
                    );
                    output.push_back(
                        static_cast<char>(0x80 | (codepoint & 0x3f))
                    );
                }
                else
                {
                    output.push_back(
                        static_cast<char>(0xf0 | (codepoint >> 18))
                    );
                    output.push_back(
                        static_cast<char>(
                            0x80 | ((codepoint >> 12) & 0x3f)
                        )
                    );
                    output.push_back(
                        static_cast<char>(
                            0x80 | ((codepoint >> 6) & 0x3f)
                        )
                    );
                    output.push_back(
                        static_cast<char>(0x80 | (codepoint & 0x3f))
                    );
                }
            }

            std::string parse_string()
            {
                expect('"');
                std::string output;

                while (position_ < text_.size())
                {
                    const unsigned char value =
                        static_cast<unsigned char>(text_[position_++]);

                    if (value == '"')
                    {
                        return output;
                    }

                    if (value < 0x20)
                    {
                        throw std::runtime_error(
                            "Control byte in JSON string."
                        );
                    }

                    if (value != '\\')
                    {
                        output.push_back(static_cast<char>(value));
                        continue;
                    }

                    if (position_ >= text_.size())
                    {
                        throw std::runtime_error(
                            "Incomplete JSON escape."
                        );
                    }

                    const char escaped = text_[position_++];

                    switch (escaped)
                    {
                    case '"': output.push_back('"'); break;
                    case '\\': output.push_back('\\'); break;
                    case '/': output.push_back('/'); break;
                    case 'b': output.push_back('\b'); break;
                    case 'f': output.push_back('\f'); break;
                    case 'n': output.push_back('\n'); break;
                    case 'r': output.push_back('\r'); break;
                    case 't': output.push_back('\t'); break;

                    case 'u':
                    {
                        std::uint32_t codepoint = parse_hex4();

                        if (codepoint >= 0xd800 && codepoint <= 0xdbff)
                        {
                            if (position_ + 2 > text_.size() ||
                                text_[position_] != '\\' ||
                                text_[position_ + 1] != 'u')
                            {
                                throw std::runtime_error(
                                    "High surrogate needs a low surrogate."
                                );
                            }

                            position_ += 2;
                            const std::uint32_t low = parse_hex4();

                            if (low < 0xdc00 || low > 0xdfff)
                            {
                                throw std::runtime_error(
                                    "Invalid low surrogate."
                                );
                            }

                            codepoint =
                                0x10000 +
                                ((codepoint - 0xd800) << 10) +
                                (low - 0xdc00);
                        }
                        else if (codepoint >= 0xdc00 &&
                                 codepoint <= 0xdfff)
                        {
                            throw std::runtime_error(
                                "Low surrogate has no high surrogate."
                            );
                        }

                        append_utf8(output, codepoint);
                        break;
                    }

                    default:
                        throw std::runtime_error(
                            "Unknown JSON escape."
                        );
                    }
                }

                throw std::runtime_error(
                    "Unterminated JSON string."
                );
            }

            std::map<std::wstring, std::wstring> parse_arguments()
            {
                std::map<std::wstring, std::wstring> arguments;

                expect('{');

                if (consume('}'))
                {
                    return arguments;
                }

                while (true)
                {
                    const std::wstring key =
                        to_wide(parse_string());

                    expect(':');

                    // Current IGRIS tools accept string arguments only.
                    const std::wstring value =
                        to_wide(parse_string());

                    if (!arguments.emplace(key, value).second)
                    {
                        throw std::runtime_error(
                            "Duplicate tool argument."
                        );
                    }

                    if (consume('}'))
                    {
                        return arguments;
                    }

                    expect(',');
                }
            }

            static std::wstring to_wide(const std::string& value)
            {
                if (value.empty())
                {
                    return {};
                }

                const int required = MultiByteToWideChar(
                    CP_UTF8,
                    MB_ERR_INVALID_CHARS,
                    value.data(),
                    static_cast<int>(value.size()),
                    nullptr,
                    0
                );

                if (required <= 0)
                {
                    throw std::runtime_error(
                        "Invalid UTF-8 in tool-call JSON."
                    );
                }

                std::wstring result(
                    static_cast<std::size_t>(required),
                    L'\0'
                );

                if (MultiByteToWideChar(
                        CP_UTF8,
                        MB_ERR_INVALID_CHARS,
                        value.data(),
                        static_cast<int>(value.size()),
                        result.data(),
                        required) != required)
                {
                    throw std::runtime_error(
                        "Could not decode tool-call text."
                    );
                }

                return result;
            }
        };
    }

    ToolCall parse_tool_call_json(std::string_view json)
    {
        return Parser(json).parse();
    }
}