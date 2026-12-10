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

std::filesystem::path executable_directory() {
    namespace fs = std::filesystem;
    std::error_code ec;
#if defined(__APPLE__)
    // 起動時に渡されたパス（相対表記やシンボリックリンクを含みうる）を得て、
    // Linux の /proc/self/exe と同じく実体の場所へ正規化する。エンジンは作業ディレクトリを
    // 変更しないため、相対表記も起動時と同じ基準で解決できる。
    std::string buffer(1024, '\0');
    auto size = static_cast<std::uint32_t>(buffer.size());
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
        buffer.assign(size, '\0');  // size に必要な長さ（終端NUL込み）が返る
        if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
            return {};
        }
    }
    buffer.resize(std::strlen(buffer.c_str()));
    const auto resolved = fs::canonical(fs::path(buffer), ec);
#elif defined(_WIN32)
    // 実行ファイルの絶対パスを幅広文字で得る（日本語などを含むフォルダーでも崩れない）。
    // 領域が足りないと切り詰めた長さ（領域の大きさ）が返るので、収まるまで広げる。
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
        if (buffer.size() >= 32768) {  // Windows のパスの上限
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
    // シンボリックリンクを Linux・macOS と同じく実体へ正規化する。できなければ得たパスのまま使う。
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

std::string default_bundled_eval_option_value() {
    namespace fs = std::filesystem;
    const fs::path exe_dir = executable_directory();
    if (exe_dir.empty()) return {};
    std::error_code ec;
    if (fs::is_regular_file(exe_dir / "eval" / "shidare.nnue", ec) && !ec) {
        return "eval/shidare.nnue";
    }
    ec.clear();
    if (fs::is_regular_file(exe_dir / ".." / "Resources" / "Shidare" / "eval" / "shidare.nnue", ec) && !ec) {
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
    namespace fs = std::filesystem;
    const fs::path p = path_from_text(raw);
    std::error_code ec;
    if (p.empty() || p.is_absolute() || (fs::is_regular_file(p, ec) && !ec)) {
        return p;
    }
    const fs::path exe_dir = executable_directory();
    if (!exe_dir.empty()) {
        const fs::path alt = exe_dir / p;
        ec.clear();
        if (fs::is_regular_file(alt, ec) && !ec) {
            return alt;
        }
    }
    return p;
}

std::filesystem::path resolve_book_path(const std::string& book_dir, const std::string& book_file) {
    namespace fs = std::filesystem;
    const fs::path dir = path_from_text(book_dir);
    const fs::path file = path_from_text(book_file);
    if (dir.is_absolute()) {
        return dir / file;
    }
    const fs::path exe_dir = executable_directory();
    return exe_dir.empty() ? dir / file : exe_dir / dir / file;
}

}  // namespace shogi
