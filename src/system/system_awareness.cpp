#include "system/system_awareness.hpp"

#ifndef _WIN32
#error "IGRIS system awareness currently requires Windows."
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace igris::system
{
    namespace
    {
        struct HandleCloser
        {
            void operator()(void* handle) const noexcept
            {
                if (handle != nullptr &&
                    handle != INVALID_HANDLE_VALUE)
                {
                    CloseHandle(handle);
                }
            }
        };

        using UniqueHandle =
            std::unique_ptr<void, HandleCloser>;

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

        std::string to_utf8(const std::wstring& text)
        {
            if (text.empty())
            {
                return {};
            }

            const int required = WideCharToMultiByte(
                CP_UTF8,
                WC_ERR_INVALID_CHARS,
                text.data(),
                static_cast<int>(text.size()),
                nullptr,
                0,
                nullptr,
                nullptr
            );

            if (required <= 0)
            {
                throw std::runtime_error(
                    "Could not encode a path as UTF-8."
                );
            }

            std::string result(
                static_cast<std::size_t>(required),
                '\0'
            );

            const int written = WideCharToMultiByte(
                CP_UTF8,
                WC_ERR_INVALID_CHARS,
                text.data(),
                static_cast<int>(text.size()),
                result.data(),
                required,
                nullptr,
                nullptr
            );

            if (written != required)
            {
                throw std::runtime_error(
                    "Could not finish UTF-8 path conversion."
                );
            }

            return result;
        }

        std::string json_escape(const std::string& text)
        {
            std::ostringstream output;

            for (const unsigned char character : text)
            {
                switch (character)
                {
                case '"':
                    output << "\\\"";
                    break;

                case '\\':
                    output << "\\\\";
                    break;

                case '\n':
                    output << "\\n";
                    break;

                case '\r':
                    output << "\\r";
                    break;

                case '\t':
                    output << "\\t";
                    break;

                default:
                    if (character < 0x20)
                    {
                        output
                            << "\\u00"
                            << std::hex
                            << std::setw(2)
                            << std::setfill('0')
                            << static_cast<unsigned int>(character)
                            << std::dec;
                    }
                    else
                    {
                        output << static_cast<char>(character);
                    }
                    break;
                }
            }

            return output.str();
        }

        std::string utc_timestamp()
        {
            const auto now = std::chrono::system_clock::now();
            const std::time_t value =
                std::chrono::system_clock::to_time_t(now);

            std::tm utc{};

            if (gmtime_s(&utc, &value) != 0)
            {
                throw std::runtime_error(
                    "Could not create an event timestamp."
                );
            }

            std::ostringstream output;
            output << std::put_time(
                &utc,
                "%Y-%m-%dT%H:%M:%SZ"
            );

            return output.str();
        }

        void write_event(
            std::ofstream& log,
            FileChangeKind kind,
            const std::filesystem::path& path
        )
        {
            const std::string timestamp = utc_timestamp();
            const std::string action = to_utf8(std::wstring(change_name(kind)));
            const std::string utf8_path = to_utf8(path.native());

            log
                << "{\"timestamp_utc\":\""
                << json_escape(timestamp)
                << "\",\"event\":\""
                << json_escape(action)
                << "\",\"path\":\""
                << json_escape(utf8_path)
                << "\"}\n";

            log.flush();

            if (!log)
            {
                throw std::runtime_error(
                    "Could not write the file event log."
                );
            }
        }

        struct WindowCollection
        {
            std::vector<WindowInfo> windows;
            bool callback_failed = false;
        };

        BOOL CALLBACK collect_window(
            HWND window,
            LPARAM parameter
        )
        {
            auto* collection =
                reinterpret_cast<WindowCollection*>(parameter);

            try
            {
                if (!IsWindowVisible(window))
                {
                    return TRUE;
                }

                const int title_length =
                    GetWindowTextLengthW(window);

                if (title_length <= 0)
                {
                    return TRUE;
                }

                std::wstring title(
                    static_cast<std::size_t>(title_length) + 1,
                    L'\0'
                );

                const int copied = GetWindowTextW(
                    window,
                    title.data(),
                    title_length + 1
                );

                if (copied <= 0)
                {
                    return TRUE;
                }

                title.resize(static_cast<std::size_t>(copied));

                DWORD process_id = 0;
                GetWindowThreadProcessId(window, &process_id);

                std::wstring process_path;
                HANDLE process = OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION,
                    FALSE,
                    process_id
                );

                if (process != nullptr)
                {
                    UniqueHandle process_guard(process);
                    std::wstring path(32768, L'\0');
                    DWORD path_length =
                        static_cast<DWORD>(path.size());

                    if (QueryFullProcessImageNameW(
                            process,
                            0,
                            path.data(),
                            &path_length))
                    {
                        path.resize(path_length);
                        process_path = std::move(path);
                    }
                }

                collection->windows.push_back(WindowInfo{
                    reinterpret_cast<std::uintptr_t>(window),
                    static_cast<unsigned long>(process_id),
                    std::move(title),
                    std::move(process_path)
                });

                return TRUE;
            }
            catch (...)
            {
                collection->callback_failed = true;
                return FALSE;
            }
        }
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

    std::vector<WindowInfo> list_visible_windows()
    {
        WindowCollection collection;

        SetLastError(ERROR_SUCCESS);

        const BOOL success = EnumWindows(
            collect_window,
            reinterpret_cast<LPARAM>(&collection)
        );

        if (collection.callback_failed)
        {
            throw std::runtime_error(
                "Could not collect all visible windows."
            );
        }

        if (!success)
        {
            const DWORD error = GetLastError();

            throw std::system_error(
                static_cast<int>(error),
                std::system_category(),
                "EnumWindows failed"
            );
        }

        std::sort(
            collection.windows.begin(),
            collection.windows.end(),
            [](const WindowInfo& left, const WindowInfo& right)
            {
                return left.title < right.title;
            }
        );

        return collection.windows;
    }

    void watch_directory(
        const std::filesystem::path& root,
        const std::filesystem::path& event_log
    )
    {
        validate_directory(root);

        std::ofstream log(event_log, std::ios::binary | std::ios::app);

        if (!log)
        {
            throw std::runtime_error(
                "Could not open the event log for writing."
            );
        }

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
            throw std::system_error(
                static_cast<int>(GetLastError()),
                std::system_category(),
                "Could not open the directory for monitoring"
            );
        }

        UniqueHandle directory_guard(directory);

        alignas(DWORD) std::array<std::byte, 64 * 1024> buffer{};

        std::wcout
            << L"Watching: " << root.native() << L'\n'
            << L"Event log: " << event_log.native() << L'\n'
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
                        << L"Warning: Windows may have missed changes. "
                        << L"Run inventory again.\n";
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
            const std::size_t name_offset =
                offsetof(FILE_NOTIFY_INFORMATION, FileName);

            while (offset + name_offset <= bytes_returned)
            {
                const auto* notification =
                    reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(
                        buffer.data() + offset
                    );

                const std::size_t name_bytes =
                    notification->FileNameLength;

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

                const FileChangeKind kind =
                    convert_action(notification->Action);

                std::wcout
                    << L"[" << change_name(kind) << L"] "
                    << full_path.native() << L'\n';

                write_event(log, kind, full_path);

                if (notification->NextEntryOffset == 0 ||
                    notification->NextEntryOffset >
                        bytes_returned - offset)
                {
                    break;
                }

                offset += notification->NextEntryOffset;
            }
        }
    }

    void launch_application(
        const std::filesystem::path& application
    )
    {
        std::error_code error;

        if (!std::filesystem::exists(application, error) || error)
        {
            throw std::runtime_error(
                "The application path does not exist."
            );
        }

        const auto result = ShellExecuteW(
            nullptr,
            L"open",
            application.c_str(),
            nullptr,
            nullptr,
            SW_SHOWNORMAL
        );

        const auto numeric_result =
            reinterpret_cast<std::intptr_t>(result);

        if (numeric_result <= 32)
        {
            throw std::runtime_error(
                "Windows could not launch the application."
            );
        }
    }

    void control_window(
        std::uintptr_t handle,
        WindowAction action
    )
    {
        HWND window = reinterpret_cast<HWND>(handle);

        if (window == nullptr || !IsWindow(window))
        {
            throw std::runtime_error(
                "The window handle is invalid or no longer exists."
            );
        }

        switch (action)
        {
        case WindowAction::minimize:
            ShowWindow(window, SW_MINIMIZE);
            return;

        case WindowAction::restore:
            ShowWindow(window, SW_RESTORE);
            return;

        case WindowAction::close:
            if (!PostMessageW(window, WM_CLOSE, 0, 0))
            {
                throw std::system_error(
                    static_cast<int>(GetLastError()),
                    std::system_category(),
                    "Could not send the window close request"
                );
            }
            return;
        }

        throw std::runtime_error("Unknown window action.");
    }
}