#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

namespace igris::system
{
    struct FileEntry
    {
        std::filesystem::path path;
        std::uintmax_t size_bytes = 0;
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

    std::vector<FileEntry> list_files(
        const std::filesystem::path& root
    );

    std::wstring_view change_name(FileChangeKind kind);

    void watch_directory(
        const std::filesystem::path& root
    );
}