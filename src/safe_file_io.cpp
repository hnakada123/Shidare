#include "safe_file_io.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace shogi {

BoundedRegularFile::~BoundedRegularFile() noexcept { close(); }

BoundedRegularFile::BoundedRegularFile(BoundedRegularFile&& other) noexcept
#ifdef _WIN32
    : handle_(std::exchange(other.handle_, nullptr)),
#else
    : fd_(std::exchange(other.fd_, -1)),
#endif
      file_size_(other.file_size_),
      max_bytes_(other.max_bytes_),
      total_read_(other.total_read_),
      eof_(other.eof_),
      io_error_(other.io_error_),
      buf_(other.buf_),
      buf_pos_(other.buf_pos_),
      buf_len_(other.buf_len_) {
    other.file_size_ = 0;
    other.max_bytes_ = 0;
    other.total_read_ = 0;
    other.eof_ = false;
    other.io_error_ = false;
    other.buf_pos_ = 0;
    other.buf_len_ = 0;
}

BoundedRegularFile& BoundedRegularFile::operator=(BoundedRegularFile&& other) noexcept {
    if (this != &other) {
        close();
#ifdef _WIN32
        handle_ = std::exchange(other.handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
        file_size_ = other.file_size_;
        max_bytes_ = other.max_bytes_;
        total_read_ = other.total_read_;
        eof_ = other.eof_;
        io_error_ = other.io_error_;
        buf_ = other.buf_;
        buf_pos_ = other.buf_pos_;
        buf_len_ = other.buf_len_;
        other.file_size_ = 0;
        other.max_bytes_ = 0;
        other.total_read_ = 0;
        other.eof_ = false;
        other.io_error_ = false;
        other.buf_pos_ = 0;
        other.buf_len_ = 0;
    }
    return *this;
}

void BoundedRegularFile::close() noexcept {
#ifdef _WIN32
    if (handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    file_size_ = 0;
    max_bytes_ = 0;
    total_read_ = 0;
    eof_ = false;
    io_error_ = false;
    buf_pos_ = 0;
    buf_len_ = 0;
}

bool BoundedRegularFile::is_open() const noexcept {
#ifdef _WIN32
    return handle_ != nullptr;
#else
    return fd_ >= 0;
#endif
}

bool BoundedRegularFile::open(const std::filesystem::path& path, std::uint64_t max_bytes,
                              bool reject_symlink, SafeReadError* error_out) {
    close();
    const auto fail = [&](SafeReadError err) {
        if (error_out) *error_out = err;
        return false;
    };
    if (path.empty()) return fail(SafeReadError::NotFound);

#ifdef _WIN32
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | (reject_symlink ? FILE_FLAG_OPEN_REPARSE_POINT : 0U);
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            return fail(SafeReadError::NotFound);
        }
        // FILE_FLAG_BACKUP_SEMANTICS なしの CreateFileW はディレクトリを ERROR_ACCESS_DENIED で拒否する。
        // 開き方は変えず（バックアップ特権を使わない）、属性を見て非通常ファイルとして分類し直す。
        if (err == ERROR_ACCESS_DENIED) {
            const DWORD attrs = GetFileAttributesW(path.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                return fail(SafeReadError::NotRegularFile);
            }
        }
        return fail(SafeReadError::IoError);
    }
    if (GetFileType(h) != FILE_TYPE_DISK) {
        CloseHandle(h);
        return fail(SafeReadError::NotRegularFile);
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(h, &info)) {
        CloseHandle(h);
        return fail(SafeReadError::IoError);
    }
    if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
        (reject_symlink && (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0)) {
        CloseHandle(h);
        return fail(SafeReadError::NotRegularFile);
    }
    const std::uint64_t size = (static_cast<std::uint64_t>(info.nFileSizeHigh) << 32) |
                               static_cast<std::uint64_t>(info.nFileSizeLow);
    if (size > max_bytes) {
        CloseHandle(h);
        return fail(SafeReadError::TooLarge);
    }
    handle_ = static_cast<void*>(h);
    file_size_ = size;
    max_bytes_ = max_bytes;
#else
    int flags = O_RDONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC;
    if (reject_symlink) flags |= O_NOFOLLOW;
    const std::string native = path.string();
    if (native.find('\0') != std::string::npos) return fail(SafeReadError::NotFound);
    const int fd = ::open(native.c_str(), flags);
    if (fd < 0) {
        if (errno == ENOENT || errno == ENOTDIR) return fail(SafeReadError::NotFound);
        if (errno == ELOOP) return fail(SafeReadError::NotRegularFile);
        return fail(SafeReadError::IoError);
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return fail(SafeReadError::IoError);
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail(SafeReadError::NotRegularFile);
    }
    if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) > max_bytes) {
        ::close(fd);
        return fail(SafeReadError::TooLarge);
    }
    const int cur_flags = ::fcntl(fd, F_GETFL);
    if (cur_flags >= 0 && (cur_flags & O_NONBLOCK) != 0) {
        (void)::fcntl(fd, F_SETFL, cur_flags & ~O_NONBLOCK);
    }
    fd_ = fd;
    file_size_ = static_cast<std::uint64_t>(st.st_size);
    max_bytes_ = max_bytes;
#endif
    if (error_out) *error_out = SafeReadError::None;
    return true;
}

bool BoundedRegularFile::refill_buffer() {
    if (!is_open() || eof_ || io_error_) return false;
    buf_pos_ = 0;
    buf_len_ = 0;
    if (total_read_ > max_bytes_) {
        io_error_ = true;
        return false;
    }
    // ファイルがオープン後に伸長した場合に超過を検出できるよう 1 バイト余分に読む
    const std::uint64_t allowance = (max_bytes_ - total_read_) + 1ULL;
    const std::size_t to_read = static_cast<std::size_t>(
        std::min<std::uint64_t>(buf_.size(), allowance));
#ifdef _WIN32
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(handle_), buf_.data(), static_cast<DWORD>(to_read), &got, nullptr)) {
        io_error_ = true;
        return false;
    }
    if (got == 0) {
        eof_ = true;
        return false;
    }
    buf_len_ = static_cast<std::size_t>(got);
    total_read_ += static_cast<std::uint64_t>(got);
#else
    for (;;) {
        const ssize_t n = ::read(fd_, buf_.data(), to_read);
        if (n < 0) {
            if (errno == EINTR) continue;
            io_error_ = true;
            return false;
        }
        if (n == 0) {
            eof_ = true;
            return false;
        }
        buf_len_ = static_cast<std::size_t>(n);
        total_read_ += static_cast<std::uint64_t>(n);
        break;
    }
#endif
    return true;
}

bool BoundedRegularFile::read_exact(void* dst, std::size_t bytes) {
    if (!is_open() || io_error_) return false;
    auto* out = static_cast<char*>(dst);
    std::size_t remaining = bytes;
    while (remaining > 0) {
        if (buf_pos_ == buf_len_) {
            if (!refill_buffer()) return false;
        }
        const std::size_t avail = buf_len_ - buf_pos_;
        const std::size_t take = std::min(remaining, avail);
        std::memcpy(out, buf_.data() + buf_pos_, take);
        buf_pos_ += take;
        out += take;
        remaining -= take;
    }
    return total_read_ - (buf_len_ - buf_pos_) <= max_bytes_;
}

bool BoundedRegularFile::at_eof() {
    if (!is_open() || io_error_) return false;
    if (buf_pos_ < buf_len_) return false;
    if (eof_) return true;
    return !refill_buffer() && eof_ && !io_error_;
}

bool BoundedRegularFile::read_all(std::string& out, SafeReadError* error_out) {
    out.clear();
    if (!is_open()) {
        if (error_out) *error_out = SafeReadError::IoError;
        return false;
    }
    out.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(file_size_, max_bytes_)));
    for (;;) {
        if (buf_pos_ < buf_len_) {
            const std::size_t avail = buf_len_ - buf_pos_;
            if (out.size() > max_bytes_ || avail > max_bytes_ - out.size()) {
                out.clear();
                if (error_out) *error_out = SafeReadError::TooLarge;
                return false;
            }
            out.append(buf_.data() + buf_pos_, avail);
            buf_pos_ = buf_len_;
        }
        if (!refill_buffer()) {
            if (io_error_) {
                out.clear();
                if (error_out) *error_out = SafeReadError::IoError;
                return false;
            }
            break;
        }
    }
    if (error_out) *error_out = SafeReadError::None;
    return true;
}

LineReadStatus BoundedRegularFile::read_line(std::string& out, std::size_t max_line_bytes) {
    out.clear();
    if (!is_open() || io_error_) return LineReadStatus::IoError;
    bool got_any = false;
    for (;;) {
        if (buf_pos_ == buf_len_) {
            if (!refill_buffer()) {
                if (io_error_) return LineReadStatus::IoError;
                if (total_read_ > max_bytes_) return LineReadStatus::FileTooLarge;
                if (!got_any) return LineReadStatus::Eof;
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return LineReadStatus::Ok;
            }
        }
        const std::size_t unread_before = buf_len_ - buf_pos_;
        const char* start = buf_.data() + buf_pos_;
        const void* nl_ptr = std::memchr(start, '\n', unread_before);
        const std::size_t chunk_len = nl_ptr
            ? static_cast<std::size_t>(static_cast<const char*>(nl_ptr) - start)
            : unread_before;
        const std::size_t consumed = nl_ptr ? (chunk_len + 1) : chunk_len;
        const std::uint64_t read_so_far = total_read_ - (unread_before - consumed);
        if (read_so_far > max_bytes_) {
            out.clear();
            return LineReadStatus::FileTooLarge;
        }
        // '\r\n' の末尾 '\r' を考慮して 1 バイト猶予し、除去後に厳密判定する
        if (out.size() + chunk_len > max_line_bytes + 1) {
            out.clear();
            return LineReadStatus::LineTooLong;
        }
        out.append(start, chunk_len);
        buf_pos_ += consumed;
        got_any = true;
        if (nl_ptr) {
            if (!out.empty() && out.back() == '\r') out.pop_back();
            if (out.size() > max_line_bytes) {
                out.clear();
                return LineReadStatus::LineTooLong;
            }
            return LineReadStatus::Ok;
        }
    }
}

}  // namespace shogi
