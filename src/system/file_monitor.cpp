#include "system/file_monitor.hpp"

#ifndef _WIN32
#error "IGRIS system file monitoring currently requires Windows."
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

#include <array>
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

namespace igris::system
{
    namespace
    {
        FileChangeKind convert_action(DWORD action)
        {
            switch (action)
            {
            case FILE_ACTION_ADDED:
                return FileChangeKind::created;

            case FILE_ACTION_REMOVED:
                return FileChangeKind::removed;

            case FILE_ACTION_MODIFIED:
                return FileChangeKind::modified;

            case FILE_ACTION_RENAMED_OLD_NAME:
                return FileChangeKind::renamed_from;

            case FILE_ACTION_RENAMED_NEW_NAME:
                return FileChangeKind::renamed_to;

            default:
                return FileChangeKind::unknown;
            }
        }

        void validate_directory(
            const std::filesystem::path& root
        )
        {
            std::error_code error;

            if (!std::filesystem::exists(root, error) || error)
            {
                throw std::runtime_error(
                    "The requested path does not exist."
                );
            }

            if (!std::filesystem::is_directory(root, error) || error)
            {
                throw std::runtime_error(
                    "The requested path is not a directory."
                );
            }
        }
    }

    std::vector<FileEntry> list_files(
        const std::filesystem::path& root
    )
    {
        validate_directory(root);

        std::vector<FileEntry> entries;
        std::error_code error;

        std::filesystem::recursive_directory_iterator iterator(
            root,
            std::filesystem::directory_options::skip_permission_denied,
            error
        );

        const std::filesystem::recursive_directory_iterator end;

        if (error)
        {
            throw std::runtime_error(
                "Could not begin scanning the directory."
            );
        }

        while (iterator != end)
        {
            const auto path = iterator->path();
            std::error_code item_error;

            if (iterator->is_regular_file(item_error) && !item_error)
            {
                const auto size =
                    std::filesystem::file_size(path, item_error);

                if (!item_error)
                {
                    entries.push_back(FileEntry{path, size});
                }
            }

            iterator.increment(error);

            if (error)
            {
                // Clear an individual traversal error and keep scanning
                // entries that are still accessible.
                error.clear();
            }
        }

        std::sort(
            entries.begin(),
            entries.end(),
            [](const FileEntry& left, const FileEntry& right)
            {
                return left.path.native() < right.path.native();
            }
        );

        return entries;
    }

    std::wstring_view change_name(FileChangeKind kind)
    {
        switch (kind)
        {
        case FileChangeKind::created:
            return L"created";

        case FileChangeKind::removed:
            return L"removed";

        case FileChangeKind::modified:
            return L"modified";

        case FileChangeKind::renamed_from:
            return L"renamed-from";

        case FileChangeKind::renamed_to:
            return L"renamed-to";

        default:
            return L"unknown";
        }
    }

    void watch_directory(const std::filesystem::path& root)
    {
        validate_directory(root);

        HANDLE directory = CreateFileW(
            root.c_str(),
            FILE_LIST_DIRECTORY,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            nullptr
        );

        if (directory == INVALID_HANDLE_VALUE)
        {
            throw std::runtime_error(
                "Windows could not open the directory for monitoring."
            );
        }

        struct HandleCloser
        {
            void operator()(void* handle) const noexcept
            {
                if (handle != nullptr && handle != INVALID_HANDLE_VALUE)
                {
                    CloseHandle(handle);
                }
            }
        };

        std::unique_ptr<void, HandleCloser> directory_guard(directory);

        alignas(DWORD) std::array<std::byte, 64 * 1024> buffer{};

        std::wcout
            << L"Watching: " << root.native() << L'\n'
            << L"Press Ctrl+C to stop.\n";

        while (true)
        {
            DWORD bytes_returned = 0;

            const BOOL success = ReadDirectoryChangesW(
                directory,
                buffer.data(),
                static_cast<DWORD>(buffer.size()),
                TRUE,
                FILE_NOTIFY_CHANGE_FILE_NAME |
                    FILE_NOTIFY_CHANGE_DIR_NAME |
                    FILE_NOTIFY_CHANGE_LAST_WRITE |
                    FILE_NOTIFY_CHANGE_SIZE |
                    FILE_NOTIFY_CHANGE_ATTRIBUTES |
                    FILE_NOTIFY_CHANGE_CREATION,
                &bytes_returned,
                nullptr,
                nullptr
            );

            if (!success)
            {
                const DWORD error = GetLastError();

                if (error == ERROR_NOTIFY_ENUM_DIR)
                {
                    std::wcerr
                        << L"Warning: Windows reported that some changes "
                        << L"may have been missed. Run inventory again.\n";
                    continue;
                }

                throw std::system_error(
                    static_cast<int>(error),
                    std::system_category(),
                    "ReadDirectoryChangesW failed"
                );
            }

            if (bytes_returned == 0)
            {
                continue;
            }

            std::size_t offset = 0;

            while (offset + offsetof(FILE_NOTIFY_INFORMATION, FileName)
                       <= bytes_returned)
            {
                const auto* notification =
                    reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(
                        buffer.data() + offset
                    );

                const std::size_t name_bytes =
                    notification->FileNameLength;

                const std::size_t name_offset =
                    offsetof(FILE_NOTIFY_INFORMATION, FileName);

                if (name_bytes % sizeof(wchar_t) != 0 ||
                    offset + name_offset + name_bytes > bytes_returned)
                {
                    break;
                }

                const std::wstring relative_name(
                    notification->FileName,
                    name_bytes / sizeof(wchar_t)
                );

                const auto full_path =
                    root / std::filesystem::path(relative_name);

                std::wcout
                    << L"[" << change_name(
                        convert_action(notification->Action)
                    ) << L"] "
                    << full_path.native()
                    << L'\n';

                if (notification->NextEntryOffset == 0)
                {
                    break;
                }

                if (notification->NextEntryOffset >
                    bytes_returned - offset)
                {
                    break;
                }

                offset += notification->NextEntryOffset;
            }
        }
    }
}
