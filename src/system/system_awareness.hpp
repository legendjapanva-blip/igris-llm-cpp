#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace igris::system
{
    struct FileEntry
    {
        std::filesystem::path path;
        std::uintmax_t size_bytes = 0;
    };

    struct WindowInfo
    {
        std::uintptr_t handle = 0;
        unsigned long process_id = 0;
        std::wstring title;
        std::wstring process_path;
    };

    enum class FileChangeKind
    {
        created,
        removed,
        modified,
        renamed_from,
        renamed_to,
        unknown
    };

    enum class WindowAction
    {
        minimize,
        restore,
        close
    };

    std::vector<FileEntry> list_files(
        const std::filesystem::path& root
    );

    std::vector<WindowInfo> list_visible_windows();

    std::wstring_view change_name(FileChangeKind kind);

    void watch_directory(
        const std::filesystem::path& root,
        const std::filesystem::path& event_log
    );

    void launch_application(
        const std::filesystem::path& application
    );

    void control_window(
        std::uintptr_t handle,
        WindowAction action
    );
}