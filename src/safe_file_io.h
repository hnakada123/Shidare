#pragma once

// 非信頼・外部指定ファイルの安全なオープン（シンボリックリンク非追従・FIFO/デバイス非ブロック拒否）と
// 有界読み込み・有界行読み込みを提供する共通基盤（セキュリティ監査 M6）。

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace shogi {

enum class SafeReadError {
    None,
    NotFound,
    NotRegularFile,
    TooLarge,
    IoError,
};

enum class LineReadStatus {
    Ok,
    Eof,
    LineTooLong,
    FileTooLarge,
    IoError,
};

class BoundedRegularFile {
public:
    BoundedRegularFile() noexcept = default;
    ~BoundedRegularFile() noexcept;

    BoundedRegularFile(const BoundedRegularFile&) = delete;
    BoundedRegularFile& operator=(const BoundedRegularFile&) = delete;
    BoundedRegularFile(BoundedRegularFile&& other) noexcept;
    BoundedRegularFile& operator=(BoundedRegularFile&& other) noexcept;

    /// 通常ファイルのみを非ブロックかつシンボリックリンク非追従（reject_symlink=true）で開く。
    bool open(const std::filesystem::path& path, std::uint64_t max_bytes,
              bool reject_symlink = true, SafeReadError* error_out = nullptr);

    void close() noexcept;
    bool is_open() const noexcept;
    std::uint64_t file_size() const noexcept { return file_size_; }

    /// 正確に bytes バイト読み込む（EOF や上限超過時は false）。
    bool read_exact(void* dst, std::size_t bytes);

    /// これ以上 1 バイトも残っていないか（EOF）を確認する。
    bool at_eof();

    /// ファイル全体を最大 max_bytes まで読み込む（上限超過時は false）。
    bool read_all(std::string& out, SafeReadError* error_out = nullptr);

    /// 1 行を最大 max_line_bytes バイト以内で読み込む（末尾の '\r' は除去する）。
    LineReadStatus read_line(std::string& out, std::size_t max_line_bytes);

private:
    bool refill_buffer();

#ifdef _WIN32
    void* handle_ = nullptr;  // HANDLE (INVALID_HANDLE_VALUE を nullptr で表現)
#else
    int fd_ = -1;
#endif
    std::uint64_t file_size_ = 0;
    std::uint64_t max_bytes_ = 0;
    std::uint64_t total_read_ = 0;
    bool eof_ = false;
    bool io_error_ = false;
    std::array<char, 65536> buf_{};
    std::size_t buf_pos_ = 0;
    std::size_t buf_len_ = 0;
};

}  // namespace shogi
