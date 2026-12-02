#include "engine_paths.h"

#include <system_error>

#if defined(__APPLE__)
#include <mach-o/dyld.h>

#include <cstdint>
#include <cstring>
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
#else
    const auto resolved = fs::read_symlink("/proc/self/exe", ec);
#endif
    if (ec) {
        return {};
    }
    return resolved.parent_path();
}

std::filesystem::path default_bundled_eval_path() {
    namespace fs = std::filesystem;
    const fs::path exe_dir = executable_directory();
    if (exe_dir.empty()) return {};
    std::error_code ec;
    const fs::path candidate = exe_dir / "eval" / "shidare.nnue";
    if (fs::is_regular_file(candidate, ec) && !ec) {
        return candidate;
    }
    return {};
}

std::string resolve_eval_file_path(const std::string& raw) {
    namespace fs = std::filesystem;
    if (raw.empty() || raw == "<empty>") return raw;
    fs::path p(raw);
    std::error_code ec;
    if (p.is_absolute() || (fs::is_regular_file(p, ec) && !ec)) {
        return raw;
    }
    const fs::path exe_dir = executable_directory();
    if (!exe_dir.empty()) {
        const fs::path alt = exe_dir / p;
        ec.clear();
        if (fs::is_regular_file(alt, ec) && !ec) {
            return alt.string();
        }
    }
    return raw;
}

std::filesystem::path resolve_book_path(const std::string& book_dir, const std::string& book_file) {
    namespace fs = std::filesystem;
    const fs::path dir(book_dir);
    if (dir.is_absolute()) {
        return dir / book_file;
    }
    const fs::path exe_dir = executable_directory();
    return exe_dir.empty() ? dir / book_file : exe_dir / dir / book_file;
}

}  // namespace shogi
