
#pragma once

#include <string>
#include <string_view>
#include <fstream>
#include <mutex>

namespace igris::core {

enum class LogLevel {
    INFO,
    WARNING,
    ERROR,
    DEBUG
};

class Logger {
public:

    static bool initialize(const std::string& file);

    static void write(
        LogLevel level,
        std::string_view message
    );

    static void shutdown();

private:

    static std::ofstream log_stream;
    static std::mutex log_mutex;

};

}

 