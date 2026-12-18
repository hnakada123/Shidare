#include "engine_paths.h"

#include <system_error>

#include "path_text.h"

#if defined(__APPLE__)
#include <mach-o/dyld.h>

#include <cstdint>
#include <cstring>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace shogi {

namespace {

namespace fs = std::filesystem;

bool is_existing_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

fs::path compute_executable_directory() {
    std::error_code ec;
#if defined(__APPLE__)
    std::string buffer(1024, '\0');
    auto size = static_cast<std::uint32_t>(buffer.size());
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
        buffer.assign(size, '\0');
        if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
            return {};
        }
    }
    buffer.resize(std::strlen(buffer.c_str()));
    const auto resolved = fs::canonical(fs::path(buffer), ec);
#elif defined(_WIN32)
    std::wstring buffer(260, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < buffer.size()) {
            buffer.resize(length);
            break;
        }
        if (buffer.size() >= 32768) {
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
    auto resolved = fs::canonical(fs::path(buffer), ec);
    if (ec) {
        ec.clear();
        resolved = fs::path(buffer);
    }
#else
    const auto resolved = fs::read_symlink("/proc/self/exe", ec);
#endif
    if (ec) {
        return {};
    }
    return resolved.parent_path();
}

#if defined(__APPLE__)
fs::path macos_resources_root(const fs::path& exe_dir) {
    return exe_dir / ".." / "Resources" / "Shidare";
}
#endif

bool has_nul(const std::string& raw) {
    return raw.find('\0') != std::string::npos;
}

bool is_safe_book_filename(const std::string& raw) {
    return !raw.empty() && !has_nul(raw) && raw != "." && raw != ".." &&
           raw.find('/') == std::string::npos && raw.find('\\') == std::string::npos &&
           raw.find(':') == std::string::npos;
}

fs::path find_in_exe_or_bundle(const fs::path& exe_dir, const fs::path& rel) {
    const fs::path beside_exe = exe_dir / rel;
    if (is_existing_file(beside_exe)) return beside_exe;
#if defined(__APPLE__)
    const fs::path in_bundle = macos_resources_root(exe_dir) / rel;
    if (is_existing_file(in_bundle)) return in_bundle;
#endif
    return {};
}

}  // namespace

const std::filesystem::path& executable_directory() {
    static const fs::path cached = compute_executable_directory();
    return cached;
}

std::filesystem::path resolve_engine_asset(AssetKind kind, const std::string& raw) {
    if (raw.empty() || has_nul(raw)) return {};
    const fs::path p = path_from_text(raw);
    if (p.empty() || p.is_absolute()) {
        return p;
    }
    const fs::path& exe_dir = executable_directory();
    if (!exe_dir.empty()) {
        if (const fs::path found = find_in_exe_or_bundle(exe_dir, p); !found.empty()) {
            return found;
        }
        // CWD フォールバックは行わず、常に実行ファイル基準で解決する（M5）
        (void)kind;
        return exe_dir / p;
    }
    return {};
}

std::string default_bundled_eval_option_value() {
    const fs::path& exe_dir = executable_directory();
    if (exe_dir.empty()) return {};
    if (is_existing_file(exe_dir / "eval" / "shidare.nnue")) {
        return "eval/shidare.nnue";
    }
#if defined(__APPLE__)
    if (is_existing_file(macos_resources_root(exe_dir) / "eval" / "shidare.nnue")) {
        return "../Resources/Shidare/eval/shidare.nnue";
    }
#endif
    return {};
}

std::filesystem::path default_bundled_eval_path() {
    const std::string rel = default_bundled_eval_option_value();
    if (rel.empty()) return {};
    return executable_directory() / rel;
}

std::filesystem::path resolve_book_path(const std::string& book_dir, const std::string& book_file) {
    if (has_nul(book_dir) || !is_safe_book_filename(book_file)) {
        return {};
    }
    const fs::path dir = path_from_text(book_dir);
    const fs::path file = path_from_text(book_file);
    if (file.empty() || file.is_absolute() || file.has_root_path()) {
        return {};
    }
    if (dir.is_absolute()) {
        return dir / file;
    }
    const fs::path rel = dir / file;
    const fs::path& exe_dir = executable_directory();
    if (exe_dir.empty()) return {};
    if (const fs::path found = find_in_exe_or_bundle(exe_dir, rel); !found.empty()) {
        return found;
    }
    return exe_dir / rel;
}

}  // namespace shogi
