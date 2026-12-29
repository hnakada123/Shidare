#include "sdata.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

thread_local std::string last_error;

void set_last_error(const std::string& msg) noexcept {
    try {
        last_error = msg;
    } catch (...) {
    }
}

struct MappedFile {
    int fd = -1;
    const shogi::SdataRecord* data = nullptr;
    std::size_t byte_size = 0;
    std::uint64_t count = 0;
    std::size_t split_begin = 0;
    std::size_t split_end = 0;
    std::size_t epoch_count = 0;
};

struct SdataReader {
    std::vector<MappedFile> files;
    // Packed (file_idx << 40) | record_idx
    std::vector<std::uint64_t> refs;
    bool weighted = false;
    std::vector<std::uint64_t> epoch_refs;
    std::size_t cursor = 0;
    std::mt19937_64 rng;

    const std::vector<std::uint64_t>& order() const noexcept { return weighted ? epoch_refs : refs; }

    void shuffle() {
        if (weighted) {
            epoch_refs.clear();
            for (const auto& f : files) {
                const auto begin = refs.begin() + static_cast<std::ptrdiff_t>(f.split_begin);
                const auto end = refs.begin() + static_cast<std::ptrdiff_t>(f.split_end);
                const auto size = f.split_end - f.split_begin;
                if (!size) continue;
                for (auto complete = f.epoch_count / size; complete > 0; --complete) {
                    epoch_refs.insert(epoch_refs.end(), begin, end);
                }
                const auto extra = f.epoch_count % size;
                if (extra) std::sample(begin, end, std::back_inserter(epoch_refs), extra, rng);
            }
        }
        auto& indices = weighted ? epoch_refs : refs;
        std::shuffle(indices.begin(), indices.end(), rng);
        cursor = 0;
    }

    ~SdataReader() {
        for (auto& f : files) {
            if (f.data && f.byte_size > 0) munmap(const_cast<shogi::SdataRecord*>(f.data), f.byte_size);
            if (f.fd >= 0) close(f.fd);
        }
    }
};

struct StreamFile {
    const shogi::SdataRecord* data = nullptr;
    std::size_t byte_size = 0;
    std::size_t count = 0;
    std::size_t cursor = 0;
    double weight = 0.0;
    double credit = 0.0;
};

struct SdataStreamReader {
    std::vector<StreamFile> files;
    std::mt19937_64 rng;
    int mirror_prob_pct = 50;
    std::size_t last_active_file = 0;

    ~SdataStreamReader() {
        for (auto& f : files) {
            if (f.data && f.byte_size > 0) {
                munmap(const_cast<shogi::SdataRecord*>(f.data), f.byte_size);
            }
        }
    }
};

}  // namespace

extern "C" {

// sdata_open が nullptr を返したときの理由。
const char* sdata_last_error() noexcept {
    return last_error.c_str();
}

// 1 つでも開けない・大きさが記録長の倍数でない・値域外の記録を含むファイルがあれば nullptr を返す。
// 検証と train/val 分割を 1 パスへ統合し、大容量ファイルでのページ走査を半減させる。
static void* open_files(const char** paths, int num_paths, int is_val, int val_percent,
                        std::uint64_t seed, const double* weights) noexcept {
    SdataReader* reader = nullptr;
    const auto fail = [&](const char* path, const std::string& reason) -> void* {
        set_last_error(std::string(path ? path : "(null)") + ": " + reason);
        delete reader;
        reader = nullptr;
        return nullptr;
    };
    try {
        last_error.clear();
        if (!paths || num_paths <= 0) {
            return fail(nullptr, "no input files specified");
        }
        if (num_paths >= (1 << 24)) {
            return fail(nullptr, "too many input files");
        }
        reader = new SdataReader();
        reader->weighted = weights != nullptr;
        reader->rng.seed(seed);
        reader->files.reserve(static_cast<std::size_t>(num_paths));

        const std::uint64_t vp = static_cast<std::uint64_t>(std::clamp(val_percent, 0, 100));
        const bool want_val = (is_val != 0);
        std::size_t epoch_size = 0;

        for (int i = 0; i < num_paths; ++i) {
            if (!paths[i]) return fail(paths[i], "path is null");
            const int fd = open(paths[i], O_RDONLY | O_CLOEXEC);
            if (fd < 0) return fail(paths[i], std::string("cannot open: ") + std::strerror(errno));
            struct stat st{};
            if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
                close(fd);
                return fail(paths[i], "cannot stat regular file");
            }
            const std::uint64_t raw_size = static_cast<std::uint64_t>(st.st_size);
            if (raw_size == 0 || raw_size % sizeof(shogi::SdataRecord) != 0) {
                close(fd);
                return fail(paths[i], "size " + std::to_string(raw_size) + " is not a positive multiple of " +
                                          std::to_string(sizeof(shogi::SdataRecord)) + " bytes");
            }
            if (raw_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                close(fd);
                return fail(paths[i], "file size exceeds addressable size_t range");
            }
            const std::uint64_t count = raw_size / sizeof(shogi::SdataRecord);
            if (count >= (1ULL << 40)) {
                close(fd);
                return fail(paths[i], "record count exceeds 40-bit packed ref limit");
            }
            const std::size_t byte_size = static_cast<std::size_t>(raw_size);
            void* ptr = mmap(nullptr, byte_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (ptr == MAP_FAILED) {
                close(fd);
                return fail(paths[i], "mmap failed");
            }
            madvise(ptr, byte_size, MADV_SEQUENTIAL);

            MappedFile mf;
            mf.fd = fd;
            mf.data = reinterpret_cast<const shogi::SdataRecord*>(ptr);
            mf.byte_size = byte_size;
            mf.count = count;
            mf.split_begin = reader->refs.size();
            reader->files.push_back(mf);

            const std::size_t est_add = static_cast<std::size_t>(
                want_val ? (count * std::max<std::uint64_t>(1, vp) / 100 + 256)
                         : (count * (100 - std::min<std::uint64_t>(vp, 99)) / 100 + 256));
            if (reader->refs.capacity() < reader->refs.size() + est_add) {
                reader->refs.reserve(reader->refs.size() + est_add);
            }

            const std::uint64_t fbits = static_cast<std::uint64_t>(i) << 40;
            const shogi::SdataRecord* recs = mf.data;
            for (std::uint64_t ri = 0; ri < count; ++ri) {
                const shogi::SdataRecord& rec = recs[ri];
                if (!shogi::sdata_record_valid(rec)) {
                    return fail(paths[i], "record " + std::to_string(ri) + " has out-of-range fields (not .sdata?)");
                }
                const bool rec_is_val = (vp > 0) && ((rec.game_id % 100ULL) < vp);
                if (want_val == rec_is_val) {
                    reader->refs.push_back(fbits | ri);
                }
            }
            madvise(ptr, byte_size, MADV_RANDOM);

            auto& stored = reader->files.back();
            stored.split_end = reader->refs.size();
            const std::size_t split_count = stored.split_end - stored.split_begin;
            stored.epoch_count = split_count;
            if (weights) {
                const double w = weights[i];
                const double quota = std::round(w * static_cast<double>(split_count));
                if (!std::isfinite(w) || !(w >= 0.0 && quota < static_cast<double>(reader->epoch_refs.max_size()))) {
                    return fail(paths[i], "invalid epoch sample weight");
                }
                stored.epoch_count = static_cast<std::size_t>(quota);
                if (stored.epoch_count > reader->epoch_refs.max_size() - epoch_size) {
                    return fail(paths[i], "weighted epoch is too large");
                }
                epoch_size += stored.epoch_count;
            }
        }

        reader->cursor = 0;
        if (weights) {
            reader->epoch_refs.reserve(epoch_size);
            reader->shuffle();
        }
        return reader;
    } catch (const std::bad_alloc&) {
        return fail(nullptr, "insufficient memory");
    } catch (const std::exception& e) {
        return fail(nullptr, e.what());
    } catch (...) {
        return fail(nullptr, "unexpected internal error");
    }
}

void* sdata_open(const char** paths, int num_paths, int is_val, int val_percent, std::uint64_t seed) noexcept {
    return open_files(paths, num_paths, is_val, val_percent, seed, nullptr);
}

void* sdata_open_weighted(const char** paths, int num_paths, int val_percent, std::uint64_t seed,
                          const double* weights) noexcept {
    return open_files(paths, num_paths, 0, val_percent, seed, weights);
}

std::uint64_t sdata_file_epoch_count(void* handle, int file) noexcept {
    const auto* reader = static_cast<SdataReader*>(handle);
    if (!reader || file < 0 || static_cast<std::size_t>(file) >= reader->files.size()) return 0;
    return reader->files[static_cast<std::size_t>(file)].epoch_count;
}

void sdata_close(void* handle) noexcept {
    delete static_cast<SdataReader*>(handle);
}

std::uint64_t sdata_count(void* handle) noexcept {
    auto* reader = static_cast<SdataReader*>(handle);
    return reader ? static_cast<std::uint64_t>(reader->order().size()) : 0ULL;
}

void sdata_reset(void* handle) noexcept {
    auto* reader = static_cast<SdataReader*>(handle);
    if (reader) reader->cursor = 0;
}

void sdata_shuffle(void* handle, std::uint64_t seed) noexcept {
    auto* reader = static_cast<SdataReader*>(handle);
    if (!reader) return;
    try {
        reader->rng.seed(seed);
        reader->shuffle();
    } catch (const std::exception& e) {
        set_last_error(std::string("sdata_shuffle failed: ") + e.what());
    } catch (...) {
        set_last_error("sdata_shuffle failed: unexpected internal error");
    }
}

int sdata_next_batch(void* handle,
                     int batch_size,
                     int mirror_prob_pct,
                     std::int32_t* stm_indices,
                     std::int64_t* stm_offsets,
                     std::int32_t* nstm_indices,
                     std::int64_t* nstm_offsets,
                     std::int32_t max_indices,
                     std::int32_t* out_stm_len,
                     std::int32_t* out_nstm_len,
                     std::int64_t* buckets,
                     float* scores,
                     float* wdls) noexcept {
    try {
        auto* reader = static_cast<SdataReader*>(handle);
        if (!reader || reader->cursor >= reader->order().size() || batch_size <= 0) {
            if (out_stm_len) *out_stm_len = 0;
            if (out_nstm_len) *out_nstm_len = 0;
            return 0;
        }
        if (max_indices <= 0 || !stm_indices || !stm_offsets || !nstm_indices || !nstm_offsets ||
            !buckets || !scores || !wdls) {
            set_last_error("sdata_next_batch received invalid buffer arguments");
            if (out_stm_len) *out_stm_len = 0;
            if (out_nstm_len) *out_nstm_len = 0;
            return -1;
        }

        const auto& order = reader->order();
        const std::size_t remaining = order.size() - reader->cursor;
        const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(batch_size), remaining));
        std::int32_t stm_pos = 0;
        std::int32_t nstm_pos = 0;
        constexpr int kTmpCap = 256;
        std::int32_t stm_tmp[kTmpCap];
        std::int32_t nstm_tmp[kTmpCap];
        int emitted = 0;

        for (int i = 0; i < n; ++i) {
            const std::size_t rec_cursor = reader->cursor;
            const std::uint64_t ref = order[rec_cursor];
            const std::size_t fi = static_cast<std::size_t>(ref >> 40);
            const std::uint64_t ri = ref & ((1ULL << 40) - 1ULL);
            if (fi >= reader->files.size() || ri >= reader->files[fi].count) {
                set_last_error("sdata_next_batch encountered out-of-range record reference");
                if (out_stm_len) *out_stm_len = 0;
                if (out_nstm_len) *out_nstm_len = 0;
                return -1;
            }
            const shogi::SdataRecord& rec = reader->files[fi].data[ri];

            const bool mirror = (mirror_prob_pct > 0) &&
                                (static_cast<int>(reader->rng() % 100ULL) < mirror_prob_pct);
            const shogi::Color stm = rec.stm == 0 ? shogi::Color::Black : shogi::Color::White;
            const shogi::Color nstm = shogi::opposite(stm);

            int stm_cnt = 0;
            shogi::decode_sdata_perspective(rec, stm, mirror, stm_tmp, kTmpCap, stm_cnt);
            int nstm_cnt = 0;
            shogi::decode_sdata_perspective(rec, nstm, mirror, nstm_tmp, kTmpCap, nstm_cnt);

            if (stm_cnt < 0 || nstm_cnt < 0 ||
                stm_cnt > max_indices - stm_pos || nstm_cnt > max_indices - nstm_pos) {
                if (emitted == 0) {
                    set_last_error("sdata feature buffer max_indices is too small for a single record");
                    if (out_stm_len) *out_stm_len = 0;
                    if (out_nstm_len) *out_nstm_len = 0;
                    return -1;
                }
                break;
            }

            reader->cursor = rec_cursor + 1;
            stm_offsets[emitted] = stm_pos;
            std::memcpy(stm_indices + stm_pos, stm_tmp, static_cast<std::size_t>(stm_cnt) * sizeof(std::int32_t));
            stm_pos += stm_cnt;

            nstm_offsets[emitted] = nstm_pos;
            std::memcpy(nstm_indices + nstm_pos, nstm_tmp, static_cast<std::size_t>(nstm_cnt) * sizeof(std::int32_t));
            nstm_pos += nstm_cnt;

            buckets[emitted] = static_cast<std::int64_t>(shogi::sdata_v3_bucket(rec));
            scores[emitted] = static_cast<float>(rec.score_cp);
            wdls[emitted] = rec.wdl == 2 ? 1.0f : (rec.wdl == 1 ? 0.5f : 0.0f);
            ++emitted;
        }

        if (out_stm_len) *out_stm_len = stm_pos;
        if (out_nstm_len) *out_nstm_len = nstm_pos;
        return emitted;
    } catch (const std::exception& e) {
        set_last_error(std::string("sdata_next_batch failed: ") + e.what());
        if (out_stm_len) *out_stm_len = 0;
        if (out_nstm_len) *out_nstm_len = 0;
        return -1;
    } catch (...) {
        set_last_error("sdata_next_batch failed: unexpected internal error");
        if (out_stm_len) *out_stm_len = 0;
        if (out_nstm_len) *out_nstm_len = 0;
        return -1;
    }
}

int sdata_next_batch_with_refs(void* handle,
                               int batch_size,
                               int mirror_prob_pct,
                               std::int32_t* stm_indices,
                               std::int64_t* stm_offsets,
                               std::int32_t* nstm_indices,
                               std::int64_t* nstm_offsets,
                               std::int32_t max_indices,
                               std::int32_t* out_stm_len,
                               std::int32_t* out_nstm_len,
                               std::int64_t* buckets,
                               float* scores,
                               float* wdls,
                               std::uint64_t* out_refs) noexcept {
    auto* reader = static_cast<SdataReader*>(handle);
    if (!reader || reader->cursor >= reader->order().size() || batch_size <= 0) {
        if (out_stm_len) *out_stm_len = 0;
        if (out_nstm_len) *out_nstm_len = 0;
        return 0;
    }
    const std::size_t start_cursor = reader->cursor;
    const int n = sdata_next_batch(handle, batch_size, mirror_prob_pct,
                                   stm_indices, stm_offsets, nstm_indices, nstm_offsets,
                                   max_indices, out_stm_len, out_nstm_len, buckets, scores, wdls);
    if (out_refs && n > 0) {
        const auto& order = reader->order();
        std::memcpy(out_refs, order.data() + start_cursor, static_cast<std::size_t>(n) * sizeof(std::uint64_t));
    }
    return n;
}

// 事前シャッフル済みの大規模 .sdata 群を一定メモリ（O(1) RAM, MADV_SEQUENTIAL）で巡回ストリーム読み込みする。
// part / parts により複数ワーカースレッドの初期カーソルをファイル内で等間隔に分散する。
void* sdata_stream_open(const char** paths,
                        const double* weights,
                        int num_paths,
                        int part,
                        int parts,
                        std::uint64_t seed,
                        int mirror_prob_pct) noexcept {
    SdataStreamReader* stream = nullptr;
    const auto fail = [&](const char* path, const std::string& reason) -> void* {
        set_last_error(std::string(path ? path : "(null)") + ": " + reason);
        delete stream;
        stream = nullptr;
        return nullptr;
    };
    try {
        last_error.clear();
        if (!paths || num_paths <= 0) {
            return fail(nullptr, "no input files specified");
        }
        if (num_paths >= (1 << 24)) {
            return fail(nullptr, "too many input files");
        }
        if (parts <= 0 || part < 0 || part >= parts) {
            return fail(nullptr, "invalid stream partition (part/parts)");
        }
        if (mirror_prob_pct < 0 || mirror_prob_pct > 100) {
            return fail(nullptr, "mirror_prob_pct must be in [0, 100]");
        }

        stream = new SdataStreamReader();
        stream->rng.seed(seed * 1000003ULL + static_cast<std::uint64_t>(part));
        stream->mirror_prob_pct = mirror_prob_pct;
        stream->files.reserve(static_cast<std::size_t>(num_paths));

        double total_weight = 0.0;
        std::size_t last_active = 0;
        bool has_active = false;

        for (int i = 0; i < num_paths; ++i) {
            if (!paths[i]) return fail(paths[i], "path is null");
            const int fd = open(paths[i], O_RDONLY | O_CLOEXEC);
            if (fd < 0) return fail(paths[i], std::string("cannot open: ") + std::strerror(errno));
            struct stat st{};
            if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
                close(fd);
                return fail(paths[i], "cannot stat regular file");
            }
            const std::uint64_t raw_size = static_cast<std::uint64_t>(st.st_size);
            if (raw_size == 0 || raw_size % sizeof(shogi::SdataRecord) != 0) {
                close(fd);
                return fail(paths[i], "size " + std::to_string(raw_size) + " is not a positive multiple of " +
                                          std::to_string(sizeof(shogi::SdataRecord)) + " bytes");
            }
            if (raw_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                close(fd);
                return fail(paths[i], "file size exceeds addressable size_t range");
            }
            const std::size_t byte_size = static_cast<std::size_t>(raw_size);
            const std::size_t count = byte_size / sizeof(shogi::SdataRecord);
            const double w = weights ? weights[i] : static_cast<double>(count);
            if (!std::isfinite(w) || w < 0.0) {
                close(fd);
                return fail(paths[i], "invalid stream weight");
            }

            void* ptr = mmap(nullptr, byte_size, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (ptr == MAP_FAILED) {
                return fail(paths[i], "mmap failed");
            }
            madvise(ptr, byte_size, MADV_SEQUENTIAL);

            StreamFile sf;
            sf.data = reinterpret_cast<const shogi::SdataRecord*>(ptr);
            sf.byte_size = byte_size;
            sf.count = count;
            sf.weight = w;

            std::mt19937_64 start_rng(seed + 77ULL * static_cast<std::uint64_t>(i));
            const std::size_t base = static_cast<std::size_t>(start_rng() % count);
            const std::uint64_t u_parts = static_cast<std::uint64_t>(parts);
            const std::uint64_t u_part = static_cast<std::uint64_t>(part);
            const std::size_t shift = static_cast<std::size_t>(
                (count / u_parts) * u_part + ((count % u_parts) * u_part) / u_parts);
            sf.cursor = (base + shift) % count;
            stream->files.push_back(sf);

            // 起動時の全ページ走査を避けつつ壊れたファイルや別形式を即検出するため、先頭・末尾・開始位置と等間隔標本を検査する。
            constexpr std::size_t kProbeCount = 64;
            const std::size_t step = std::max<std::size_t>(1, count / kProbeCount);
            for (std::size_t p = 0; p < count; p += step) {
                if (!shogi::sdata_record_valid(sf.data[p])) {
                    return fail(paths[i], "record " + std::to_string(p) + " has out-of-range fields (not .sdata?)");
                }
            }
            for (const std::size_t idx : {std::size_t{0}, count - 1, sf.cursor}) {
                if (!shogi::sdata_record_valid(sf.data[idx])) {
                    return fail(paths[i], "record " + std::to_string(idx) + " has out-of-range fields (not .sdata?)");
                }
            }

            if (w > 0.0) {
                total_weight += w;
                last_active = static_cast<std::size_t>(i);
                has_active = true;
            }
        }

        if (!has_active || !(total_weight > 0.0) || !std::isfinite(total_weight)) {
            return fail(nullptr, "total stream weight must be positive");
        }
        for (auto& f : stream->files) {
            f.weight /= total_weight;
        }
        stream->last_active_file = last_active;
        return stream;
    } catch (const std::bad_alloc&) {
        return fail(nullptr, "insufficient memory");
    } catch (const std::exception& e) {
        return fail(nullptr, e.what());
    } catch (...) {
        return fail(nullptr, "unexpected internal error");
    }
}

void sdata_stream_close(void* handle) noexcept {
    delete static_cast<SdataStreamReader*>(handle);
}

int sdata_stream_batch(void* handle,
                       int batch_size,
                       std::int32_t* stm_indices,
                       std::int64_t* stm_offsets,
                       std::int32_t* nstm_indices,
                       std::int64_t* nstm_offsets,
                       std::int32_t max_indices,
                       std::int32_t* out_stm_len,
                       std::int32_t* out_nstm_len,
                       std::int64_t* buckets,
                       float* scores,
                       float* wdls,
                       std::int64_t* sources) noexcept {
    try {
        auto* stream = static_cast<SdataStreamReader*>(handle);
        if (!stream || batch_size <= 0 || max_indices <= 0 || !stm_indices || !stm_offsets ||
            !nstm_indices || !nstm_offsets || !buckets || !scores || !wdls) {
            set_last_error("sdata_stream_batch received invalid arguments");
            if (out_stm_len) *out_stm_len = 0;
            if (out_nstm_len) *out_nstm_len = 0;
            return -1;
        }

        std::int32_t stm_pos = 0;
        std::int32_t nstm_pos = 0;
        constexpr int kTmpCap = 256;
        std::int32_t stm_tmp[kTmpCap];
        std::int32_t nstm_tmp[kTmpCap];
        int emitted = 0;

        for (auto& f : stream->files) {
            f.credit += f.weight * static_cast<double>(batch_size);
        }

        for (std::size_t fi = 0; fi < stream->files.size() && emitted < batch_size; ++fi) {
            auto& f = stream->files[fi];
            if (f.weight <= 0.0) continue;
            int take = (fi == stream->last_active_file)
                           ? (batch_size - emitted)
                           : static_cast<int>(f.credit);
            if (take < 0) take = 0;
            if (take > batch_size - emitted) take = batch_size - emitted;
            f.credit -= static_cast<double>(take);

            for (int k = 0; k < take; ++k) {
                const std::size_t rec_idx = f.cursor;
                const shogi::SdataRecord& rec = f.data[rec_idx];
                if (!shogi::sdata_record_valid(rec)) {
                    set_last_error("sdata_stream_batch encountered invalid record " + std::to_string(rec_idx) +
                                   " in file " + std::to_string(fi));
                    if (out_stm_len) *out_stm_len = 0;
                    if (out_nstm_len) *out_nstm_len = 0;
                    return -1;
                }
                f.cursor = (rec_idx + 1 == f.count) ? 0 : (rec_idx + 1);

                const bool mirror = (stream->mirror_prob_pct > 0) &&
                                    (static_cast<int>(stream->rng() % 100ULL) < stream->mirror_prob_pct);
                const shogi::Color stm = rec.stm == 0 ? shogi::Color::Black : shogi::Color::White;
                const shogi::Color nstm = shogi::opposite(stm);

                int stm_cnt = 0;
                shogi::decode_sdata_perspective(rec, stm, mirror, stm_tmp, kTmpCap, stm_cnt);
                int nstm_cnt = 0;
                shogi::decode_sdata_perspective(rec, nstm, mirror, nstm_tmp, kTmpCap, nstm_cnt);

                if (stm_cnt < 0 || nstm_cnt < 0 ||
                    stm_cnt > max_indices - stm_pos || nstm_cnt > max_indices - nstm_pos) {
                    set_last_error("sdata_stream_batch feature buffer max_indices is too small");
                    if (out_stm_len) *out_stm_len = 0;
                    if (out_nstm_len) *out_nstm_len = 0;
                    return -1;
                }

                stm_offsets[emitted] = stm_pos;
                std::memcpy(stm_indices + stm_pos, stm_tmp, static_cast<std::size_t>(stm_cnt) * sizeof(std::int32_t));
                stm_pos += stm_cnt;

                nstm_offsets[emitted] = nstm_pos;
                std::memcpy(nstm_indices + nstm_pos, nstm_tmp, static_cast<std::size_t>(nstm_cnt) * sizeof(std::int32_t));
                nstm_pos += nstm_cnt;

                buckets[emitted] = static_cast<std::int64_t>(shogi::sdata_v3_bucket(rec));
                scores[emitted] = static_cast<float>(rec.score_cp);
                wdls[emitted] = rec.wdl == 2 ? 1.0f : (rec.wdl == 1 ? 0.5f : 0.0f);
                if (sources) {
                    sources[emitted] = static_cast<std::int64_t>(fi);
                }
                ++emitted;
            }
        }

        if (out_stm_len) *out_stm_len = stm_pos;
        if (out_nstm_len) *out_nstm_len = nstm_pos;
        return emitted;
    } catch (const std::exception& e) {
        set_last_error(std::string("sdata_stream_batch failed: ") + e.what());
        if (out_stm_len) *out_stm_len = 0;
        if (out_nstm_len) *out_nstm_len = 0;
        return -1;
    } catch (...) {
        set_last_error("sdata_stream_batch failed: unexpected internal error");
        if (out_stm_len) *out_stm_len = 0;
        if (out_nstm_len) *out_nstm_len = 0;
        return -1;
    }
}

}  // extern "C"
