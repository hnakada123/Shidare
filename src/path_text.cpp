#include "path_text.h"

#include <limits>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace shogi {

#if defined(_WIN32)
namespace {
// code_page として text を UTF-16 に変換する。strict なら不正なバイト列で失敗（false）にする。
bool to_wide(const std::string& text, UINT code_page, bool strict, std::wstring& wide) {
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) return false;
    const DWORD flags = strict ? MB_ERR_INVALID_CHARS : 0;
    const int size = static_cast<int>(text.size());
    const int length = MultiByteToWideChar(code_page, flags, text.data(), size, nullptr, 0);
    if (length <= 0) return false;
    wide.assign(static_cast<std::size_t>(length), L'\0');
    return MultiByteToWideChar(code_page, flags, text.data(), size, wide.data(), length) == length;
}
}  // namespace
#endif

std::filesystem::path path_from_text(const std::string& text) {
#if defined(_WIN32)
    if (text.empty()) return {};
    std::wstring wide;
    if (to_wide(text, CP_UTF8, true, wide) || to_wide(text, CP_ACP, true, wide) ||
        to_wide(text, CP_ACP, false, wide)) {
        return std::filesystem::path(wide);
    }
    return {};
#else
    return std::filesystem::path(text);
#endif
}

std::string path_to_text(const std::filesystem::path& path) {
#if defined(_WIN32)
    const std::wstring& wide = path.native();
    if (wide.empty() || wide.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return {};
    }
    const int size = static_cast<int>(wide.size());
    const int length = WideCharToMultiByte(CP_UTF8, 0, wide.data(), size, nullptr, 0, nullptr, nullptr);
    if (length <= 0) return {};
    std::string text(static_cast<std::size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), size, text.data(), length, nullptr, nullptr);
    return text;
#else
    return path.string();
#endif
}

}  // namespace shogi
