
#include "core/logger.hpp"
#include <sstream>
#include <filesystem>
#include <iostream>
#include <chrono>
#include <ctime>
#include <iomanip>

namespace igris::core {

std::ofstream Logger::log_stream;
std::mutex Logger::log_mutex;

bool Logger::initialize(const std::string& file) {

    std::lock_guard<std::mutex> lock(log_mutex);

    std::filesystem::path path(file);

    if (path.has_parent_path()) {
        std::filesystem::create_directories(
            path.parent_path()
        );
    }

    log_stream.open(
        path,
        std::ios::out | std::ios::app
    );

    return log_stream.is_open();
}

void Logger::write(
    LogLevel level,
    std::string_view message
) {

    std::lock_guard<std::mutex> lock(log_mutex);

    const auto now =
        std::chrono::system_clock::to_time_t(
            std::chrono::system_clock::now()
        );

    std::tm local_time{};

#ifdef _WIN32
    localtime_s(&local_time, &now);
#else
    localtime_r(&now, &local_time);
#endif

    const char* level_name = "UNKNOWN";

    switch (level) {

        case LogLevel::INFO:
            level_name = "INFO";
            break;

        case LogLevel::WARNING:
            level_name = "WARNING";
            break;

        case LogLevel::ERROR:
            level_name = "ERROR";
            break;

        case LogLevel::DEBUG:
            level_name = "DEBUG";
            break;
    }

    std::ostringstream output;

    output << "["
           << std::put_time(&local_time, "%Y-%m-%d %H:%M:%S")
           << "] [" << level_name << "] "
           << message << '\n';

    std::cout << output.str();

    if (log_stream.is_open()) {
        log_stream << output.str();
        log_stream.flush();
    }
}

void Logger::shutdown() {

    std::lock_guard<std::mutex> lock(log_mutex);

    if (log_stream.is_open()) {
        log_stream.close();
    }
}

}
