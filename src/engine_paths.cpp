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

fs::path macos_resources_root(const fs::path& exe_dir) {
    return exe_dir / ".." / "Resources" / "Shidare";
}

}  // namespace

const std::filesystem::path& executable_directory() {
    static const fs::path cached = compute_executable_directory();
    return cached;
}

std::filesystem::path resolve_engine_asset(AssetKind kind, const std::string& raw) {
    const fs::path p = path_from_text(raw);
    if (p.empty() || p.is_absolute()) {
        return p;
    }
    if (kind != AssetKind::Book && is_existing_file(p)) {
        return p;
    }
    const fs::path& exe_dir = executable_directory();
    if (!exe_dir.empty()) {
        const fs::path beside_exe = exe_dir / p;
        if (is_existing_file(beside_exe)) {
            return beside_exe;
        }
        const fs::path in_bundle = macos_resources_root(exe_dir) / p;
        if (is_existing_file(in_bundle)) {
            return in_bundle;
        }
        if (kind == AssetKind::Book) {
            if (is_existing_file(p)) {
                return p;
            }
            return beside_exe;
        }
    }
    return p;
}

std::string default_bundled_eval_option_value() {
    const fs::path& exe_dir = executable_directory();
    if (exe_dir.empty()) return {};
    if (is_existing_file(exe_dir / "eval" / "shidare.nnue")) {
        return "eval/shidare.nnue";
    }
    if (is_existing_file(macos_resources_root(exe_dir) / "eval" / "shidare.nnue")) {
        return "../Resources/Shidare/eval/shidare.nnue";
    }
    return {};
}

std::filesystem::path default_bundled_eval_path() {
    const std::string rel = default_bundled_eval_option_value();
    if (rel.empty()) return {};
    return executable_directory() / rel;
}

std::filesystem::path resolve_eval_file_path(const std::string& raw) {
    return resolve_engine_asset(AssetKind::EvalFile, raw);
}

std::filesystem::path resolve_book_path(const std::string& book_dir, const std::string& book_file) {
    const fs::path dir = path_from_text(book_dir);
    const fs::path file = path_from_text(book_file);
    if (dir.is_absolute() || file.is_absolute()) {
        return file.is_absolute() ? file : (dir / file);
    }
    const fs::path rel = dir / file;
    const fs::path& exe_dir = executable_directory();
    if (exe_dir.empty()) {
        return rel;
    }
    const fs::path beside_exe = exe_dir / rel;
    if (is_existing_file(beside_exe)) {
        return beside_exe;
    }
    const fs::path in_bundle = macos_resources_root(exe_dir) / rel;
    if (is_existing_file(in_bundle)) {
        return in_bundle;
    }
    return beside_exe;
}

}  // namespace shogi
