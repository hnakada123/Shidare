#pragma once

// .sdata レコードの安全なバイナリ出力（AlignedBinaryStream）・単一パス JSONL パーサ・変換／検査ユーティリティ。
// shidare_datagen と shidare_sdata_tool で共有する。

#include "path_text.h"
#include "position.h"
#include "sdata_encode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#endif

namespace shogi::sdata_io {

// 固定長レコード向けバイナリ出力ストリーム:
// - --append 時の既存ファイルサイズ整列検証
// - _IONBF（レコード単位の非バッファ書き込みで途中終了時の破損を防止）
// - POSIX では FD_CLOEXEC を設定して子プロセスへの FD 漏洩を防止
template <typename RecordT>
class AlignedBinaryStream {
public:
    AlignedBinaryStream() = default;
    ~AlignedBinaryStream() { close_quietly(); }
    AlignedBinaryStream(const AlignedBinaryStream&) = delete;
    AlignedBinaryStream& operator=(const AlignedBinaryStream&) = delete;

    AlignedBinaryStream(AlignedBinaryStream&& other) noexcept
        : file_(std::exchange(other.file_, nullptr)), path_(std::move(other.path_)) {}
    AlignedBinaryStream& operator=(AlignedBinaryStream&& other) noexcept {
        if (this != &other) {
            close_quietly();
            file_ = std::exchange(other.file_, nullptr);
            path_ = std::move(other.path_);
        }
        return *this;
    }

    bool open(const std::string& path_text, bool append, std::string& error) {
        close_quietly();
        path_ = path_text;
        const std::filesystem::path fs_path = shogi::path_from_text(path_text);
        if (append) {
            std::error_code ec;
            const auto size = std::filesystem::file_size(fs_path, ec);
            if (!ec && size % sizeof(RecordT) != 0) {
                error = "Cannot append to " + path_text + ": size " + std::to_string(size) +
                        " is not a multiple of " + std::to_string(sizeof(RecordT)) + " bytes";
                return false;
            }
        }
#if defined(_WIN32)
        file_ = _wfopen(fs_path.c_str(), append ? L"ab" : L"wb");
#else
        file_ = std::fopen(fs_path.c_str(), append ? "ab" : "wb");
#endif
        if (!file_ || std::setvbuf(file_, nullptr, _IONBF, 0) != 0) {
            close_quietly();
            error = "Cannot open output file: " + path_text;
            return false;
        }
#if !defined(_WIN32)
        if (fcntl(fileno(file_), F_SETFD, FD_CLOEXEC) != 0) {
            close_quietly();
            error = "Cannot configure output file: " + path_text;
            return false;
        }
#endif
        return true;
    }

    bool write(const RecordT* records, std::size_t count) noexcept {
        if (count == 0) return true;
        return file_ != nullptr && std::fwrite(records, sizeof(RecordT), count, file_) == count;
    }

    bool close(std::string& error) {
        if (!file_) return true;
        std::FILE* f = std::exchange(file_, nullptr);
        if (std::fclose(f) != 0) {
            error = "Cannot write output file: " + path_;
            return false;
        }
        return true;
    }

    bool is_open() const noexcept { return file_ != nullptr; }

private:
    void close_quietly() noexcept {
        if (file_) {
            std::fclose(file_);
            file_ = nullptr;
        }
    }

    std::FILE* file_ = nullptr;
    std::string path_;
};

// 単一パスの軽量 JSON フラットオブジェクトパーサ（文字列と数値トップレベルフィールドを抽出）。
// エスケープ・入れ子オブジェクト／配列のスキップ・文字列中のコロン／キー名誤爆を安全に処理する。
struct JsonFlatObject {
    std::unordered_map<std::string, std::string> strings;
    std::unordered_map<std::string, double> numbers;
};

inline bool parse_json_string_literal(std::string_view text, std::size_t& pos, std::string& out) {
    if (pos >= text.size() || text[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < text.size()) {
        const char ch = text[pos++];
        if (ch == '"') return true;
        if (ch == '\\') {
            if (pos >= text.size()) return false;
            const char esc = text[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 > text.size()) return false;
                    pos += 4;
                    out.push_back('?');
                    break;
                default:
                    out.push_back(esc);
                    break;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

inline void skip_json_ws(std::string_view text, std::size_t& pos) noexcept {
    while (pos < text.size() &&
           (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' || text[pos] == '\n')) {
        ++pos;
    }
}

inline bool skip_json_value(std::string_view text, std::size_t& pos) {
    skip_json_ws(text, pos);
    if (pos >= text.size()) return false;
    const char ch = text[pos];
    if (ch == '"') {
        std::string ignored;
        return parse_json_string_literal(text, pos, ignored);
    }
    if (ch == '{' || ch == '[') {
        const char open = ch;
        const char close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++pos;
        while (pos < text.size() && depth > 0) {
            if (text[pos] == '"') {
                std::string ignored;
                if (!parse_json_string_literal(text, pos, ignored)) return false;
                continue;
            }
            if (text[pos] == open) ++depth;
            else if (text[pos] == close) --depth;
            ++pos;
        }
        return depth == 0;
    }
    while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' &&
           text[pos] != ' ' && text[pos] != '\t' && text[pos] != '\r' && text[pos] != '\n') {
        ++pos;
    }
    return true;
}

inline bool parse_json_flat_object(std::string_view line, JsonFlatObject& obj) {
    obj.strings.clear();
    obj.numbers.clear();
    std::size_t pos = 0;
    skip_json_ws(line, pos);
    if (pos >= line.size() || line[pos] != '{') return false;
    ++pos;
    while (true) {
        skip_json_ws(line, pos);
        if (pos >= line.size()) return false;
        if (line[pos] == '}') return true;

        std::string key;
        if (!parse_json_string_literal(line, pos, key)) return false;
        skip_json_ws(line, pos);
        if (pos >= line.size() || line[pos] != ':') return false;
        ++pos;
        skip_json_ws(line, pos);
        if (pos >= line.size()) return false;

        const char ch = line[pos];
        if (ch == '"') {
            std::string val;
            if (!parse_json_string_literal(line, pos, val)) return false;
            obj.strings[std::move(key)] = std::move(val);
        } else if (ch == '{' || ch == '[') {
            if (!skip_json_value(line, pos)) return false;
        } else {
            const std::size_t start = pos;
            while (pos < line.size() && line[pos] != ',' && line[pos] != '}' &&
                   line[pos] != ' ' && line[pos] != '\t' && line[pos] != '\r' && line[pos] != '\n') {
                ++pos;
            }
            const std::string token(line.substr(start, pos - start));
            if (token != "true" && token != "false" && token != "null") {
                char* end = nullptr;
                const double val = std::strtod(token.c_str(), &end);
                if (end == token.c_str() + token.size()) {
                    obj.numbers[std::move(key)] = val;
                }
            }
        }

        skip_json_ws(line, pos);
        if (pos >= line.size()) return false;
        if (line[pos] == ',') {
            ++pos;
            continue;
        }
        if (line[pos] == '}') return true;
        return false;
    }
}

inline std::uint64_t fnv1a_64(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

struct ConvertJsonlOptions {
    std::string input_path;
    std::string output_path;
    bool append = false;
    int score_limit = 3500;
};

inline int convert_jsonl_to_sdata(const ConvertJsonlOptions& opt) {
    std::ifstream in(shogi::path_from_text(opt.input_path));
    if (!in) {
        std::cerr << "Cannot open input JSONL: " << opt.input_path << "\n";
        return 1;
    }
    AlignedBinaryStream<shogi::SdataRecord> out;
    std::string error;
    if (!out.open(opt.output_path, opt.append, error)) {
        std::cerr << error << "\n";
        return 1;
    }
    std::vector<shogi::SdataRecord> pending;
    pending.reserve(4096);
    const auto flush_pending = [&]() {
        const bool ok = out.write(pending.data(), pending.size());
        pending.clear();
        return ok;
    };

    JsonFlatObject obj;
    std::string line;
    std::uint64_t written = 0;
    std::uint64_t skipped = 0;
    std::uint64_t line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        if (!parse_json_flat_object(line, obj)) {
            ++skipped;
            continue;
        }
        const auto sfen_it = obj.strings.find("sfen");
        const auto score_it = obj.numbers.find("score_cp");
        if (sfen_it == obj.strings.end() || score_it == obj.numbers.end()) {
            ++skipped;
            continue;
        }
        shogi::Position pos;
        if (!pos.set_sfen(sfen_it->second)) {
            ++skipped;
            continue;
        }
        double score_d = score_it->second;
        if (!std::isfinite(score_d) || std::abs(score_d) > 1e9) {
            ++skipped;
            continue;
        }
        const auto persp_it = obj.strings.find("perspective");
        const bool flip = (persp_it != obj.strings.end() && persp_it->second == "black" &&
                           pos.side_to_move() == shogi::Color::White);
        if (flip) score_d = -score_d;
        const int score_cp = static_cast<int>(std::llround(score_d));
        if (std::abs(score_cp) > opt.score_limit) {
            ++skipped;
            continue;
        }
        std::uint8_t wdl = 1;
        if (const auto wdl_it = obj.numbers.find("wdl"); wdl_it != obj.numbers.end()) {
            const double wdl_d = wdl_it->second;
            if (!std::isfinite(wdl_d)) {
                ++skipped;
                continue;
            }
            wdl = wdl_d > 0.75 ? 2 : (wdl_d < 0.25 ? 0 : 1);
            if (flip) wdl = static_cast<std::uint8_t>(2 - wdl);
        }
        const auto game_it = obj.strings.find("source_game");
        const std::uint64_t game_id = (game_it != obj.strings.end())
                                          ? fnv1a_64(game_it->second)
                                          : (0x9e3779b97f4a7c15ULL ^ (line_no / 32));
        shogi::SdataRecord rec;
        if (!shogi::encode_sdata(pos, score_cp, wdl, static_cast<std::uint16_t>(pos.ply_count()),
                                 game_id, rec)) {
            ++skipped;
            continue;
        }
        pending.push_back(rec);
        ++written;
        if (pending.size() >= 4096 && !flush_pending()) {
            std::cerr << "Cannot write output file: " << opt.output_path << "\n";
            return 1;
        }
    }
    if (!flush_pending()) {
        std::cerr << "Cannot write output file: " << opt.output_path << "\n";
        return 1;
    }
    if (!out.close(error)) {
        std::cerr << error << "\n";
        return 1;
    }
    std::cerr << "[convert-jsonl] wrote " << written << " records (" << skipped << " skipped) to "
              << opt.output_path << "\n";
    return 0;
}

inline int inspect_sdata(const std::string& input_path) {
    const std::filesystem::path fs_path = shogi::path_from_text(input_path);
    std::error_code ec;
    const auto file_bytes = std::filesystem::file_size(fs_path, ec);
    if (ec) {
        std::cerr << "Cannot stat " << input_path << ": " << ec.message() << "\n";
        return 1;
    }
    if (file_bytes == 0 || file_bytes % sizeof(shogi::SdataRecord) != 0) {
        std::cerr << "Invalid .sdata size: " << file_bytes << " bytes (not a multiple of "
                  << sizeof(shogi::SdataRecord) << ")\n";
        return 1;
    }
    std::ifstream in(fs_path, std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open " << input_path << "\n";
        return 1;
    }
    std::array<std::uint64_t, shogi::kNnueV3Buckets> buckets{};
    std::array<std::uint64_t, 3> wdls{};
    std::uint64_t total = 0;
    std::uint64_t invalid = 0;
    int min_score = 32767;
    int max_score = -32768;
    std::vector<shogi::SdataRecord> buf(4096);
    while (in) {
        in.read(reinterpret_cast<char*>(buf.data()),
                static_cast<std::streamsize>(buf.size() * sizeof(shogi::SdataRecord)));
        const auto got_bytes = static_cast<std::size_t>(in.gcount());
        const std::size_t n = got_bytes / sizeof(shogi::SdataRecord);
        for (std::size_t i = 0; i < n; ++i) {
            const shogi::SdataRecord& rec = buf[i];
            ++total;
            if (!shogi::sdata_record_valid(rec)) {
                ++invalid;
                continue;
            }
            ++buckets[static_cast<std::size_t>(shogi::sdata_v3_bucket(rec))];
            ++wdls[rec.wdl];
            min_score = std::min<int>(min_score, rec.score_cp);
            max_score = std::max<int>(max_score, rec.score_cp);
        }
    }
    std::cout << "records=" << total << " invalid=" << invalid
              << " wdl(L/D/W)=" << wdls[0] << "/" << wdls[1] << "/" << wdls[2];
    if (total > invalid) {
        std::cout << " score=[" << min_score << "," << max_score << "]";
    }
    std::cout << " buckets=";
    for (std::size_t b = 0; b < buckets.size(); ++b) {
        if (b > 0) std::cout << ",";
        std::cout << buckets[b];
    }
    std::cout << "\n";
    return invalid == 0 ? 0 : 1;
}

}  // namespace shogi::sdata_io
