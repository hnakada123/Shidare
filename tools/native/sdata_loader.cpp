#include "sdata.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iterator>
#include <new>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

thread_local std::string last_error;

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

    const std::vector<std::uint64_t>& order() const { return weighted ? epoch_refs : refs; }

    void shuffle() {
        if (weighted) {
            epoch_refs.clear();
            for (const auto& f : files) {
                const auto begin = refs.begin() + f.split_begin;
                const auto end = refs.begin() + f.split_end;
                const auto size = f.split_end - f.split_begin;
                if (!size) continue;
                for (auto complete = f.epoch_count / size; complete > 0; --complete)
                    epoch_refs.insert(epoch_refs.end(), begin, end);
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

}  // namespace

extern "C" {

// sdata_open が nullptr を返したときの理由。
const char* sdata_last_error() {
    return last_error.c_str();
}

// 1 つでも開けない・大きさが記録長の倍数でない・値域外の記録を含むファイルがあれば nullptr を返す。
static void* open_files(const char** paths, int num_paths, int is_val, int val_percent,
                        std::uint64_t seed, const double* weights) {
    last_error.clear();
    auto* reader = new SdataReader();
    reader->weighted = weights != nullptr;
    reader->rng.seed(seed);
    const auto fail = [&](const char* path, const std::string& reason) -> void* {
        last_error = std::string(path ? path : "(null)") + ": " + reason;
        delete reader;
        return nullptr;
    };
    std::uint64_t total_est = 0;
    for (int i = 0; i < num_paths; ++i) {
        if (!paths[i]) return fail(paths[i], "path is null");
        const int fd = open(paths[i], O_RDONLY);
        if (fd < 0) return fail(paths[i], std::string("cannot open: ") + std::strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            close(fd);
            return fail(paths[i], "cannot stat");
        }
        const std::size_t byte_size = static_cast<std::size_t>(st.st_size);
        if (byte_size == 0 || byte_size % sizeof(shogi::SdataRecord) != 0) {
            close(fd);
            return fail(paths[i], "size " + std::to_string(byte_size) + " is not a positive multiple of " +
                                      std::to_string(sizeof(shogi::SdataRecord)) + " bytes");
        }
        void* ptr = mmap(nullptr, byte_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            close(fd);
            return fail(paths[i], "mmap failed");
        }
        madvise(ptr, byte_size, MADV_WILLNEED);
        MappedFile mf;
        mf.fd = fd;
        mf.data = reinterpret_cast<const shogi::SdataRecord*>(ptr);
        mf.byte_size = byte_size;
        mf.count = byte_size / sizeof(shogi::SdataRecord);
        reader->files.push_back(mf);
        for (std::uint64_t ri = 0; ri < mf.count; ++ri) {
            if (!shogi::sdata_record_valid(mf.data[ri])) {
                return fail(paths[i], "record " + std::to_string(ri) + " has out-of-range fields (not .sdata?)");
            }
        }
        total_est += mf.count;
    }

    reader->refs.reserve(static_cast<std::size_t>(
        is_val ? (total_est * static_cast<std::uint64_t>(std::max(1, val_percent)) / 100 + 1024)
               : (total_est * static_cast<std::uint64_t>(100 - std::clamp(val_percent, 0, 99)) / 100 + 1024)));

    const std::uint64_t vp = static_cast<std::uint64_t>(std::clamp(val_percent, 0, 100));
    std::size_t epoch_size = 0;
    for (std::size_t fi = 0; fi < reader->files.size(); ++fi) {
        auto& mf = reader->files[fi];
        mf.split_begin = reader->refs.size();
        const std::uint64_t fbits = static_cast<std::uint64_t>(fi) << 40;
        for (std::uint64_t ri = 0; ri < mf.count; ++ri) {
            const std::uint64_t gid = mf.data[ri].game_id;
            const bool rec_is_val = (vp > 0) && ((gid % 100ULL) < vp);
            if ((is_val != 0) == rec_is_val) {
                reader->refs.push_back(fbits | ri);
            }
        }
        mf.split_end = reader->refs.size();
        const auto count = mf.split_end - mf.split_begin;
        mf.epoch_count = count;
        if (weights) {
            const double quota = std::round(weights[fi] * static_cast<double>(count));
            if (!(weights[fi] >= 0 && quota < static_cast<double>(reader->epoch_refs.max_size())))
                return fail(paths[fi], "invalid epoch sample weight");
            mf.epoch_count = static_cast<std::size_t>(quota);
            if (mf.epoch_count > reader->epoch_refs.max_size() - epoch_size)
                return fail(paths[fi], "weighted epoch is too large");
            epoch_size += mf.epoch_count;
        }
    }
    reader->cursor = 0;
    if (weights) {
        try {
            reader->epoch_refs.reserve(epoch_size);
        } catch (const std::bad_alloc&) {
            return fail(nullptr, "insufficient memory for weighted epoch");
        }
        reader->shuffle();
    }
    return reader;
}

void* sdata_open(const char** paths, int num_paths, int is_val, int val_percent, std::uint64_t seed) {
    return open_files(paths, num_paths, is_val, val_percent, seed, nullptr);
}

// Training draws are multiples of the per-file training count after the game-disjoint split.
void* sdata_open_weighted(const char** paths, int num_paths, int val_percent, std::uint64_t seed,
                          const double* weights) {
    return open_files(paths, num_paths, 0, val_percent, seed, weights);
}

std::uint64_t sdata_file_epoch_count(void* handle, int file) {
    const auto* reader = static_cast<SdataReader*>(handle);
    if (!reader || file < 0 || static_cast<std::size_t>(file) >= reader->files.size()) return 0;
    return reader->files[file].epoch_count;
}

void sdata_close(void* handle) {
    delete static_cast<SdataReader*>(handle);
}

std::uint64_t sdata_count(void* handle) {
    auto* reader = static_cast<SdataReader*>(handle);
    return reader ? static_cast<std::uint64_t>(reader->order().size()) : 0ULL;
}

void sdata_reset(void* handle) {
    auto* reader = static_cast<SdataReader*>(handle);
    if (reader) reader->cursor = 0;
}

void sdata_shuffle(void* handle, std::uint64_t seed) {
    auto* reader = static_cast<SdataReader*>(handle);
    if (!reader) return;
    reader->rng.seed(seed);
    reader->shuffle();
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
                     float* wdls) {
    auto* reader = static_cast<SdataReader*>(handle);
    if (!reader || reader->cursor >= reader->order().size() || batch_size <= 0) {
        if (out_stm_len) *out_stm_len = 0;
        if (out_nstm_len) *out_nstm_len = 0;
        return 0;
    }

    const auto& order = reader->order();
    const std::size_t remaining = order.size() - reader->cursor;
    const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(batch_size), remaining));
    std::int32_t stm_pos = 0;
    std::int32_t nstm_pos = 0;
    std::int32_t tmp_buf[256];

    for (int i = 0; i < n; ++i) {
        const std::uint64_t ref = order[reader->cursor++];
        const std::size_t fi = static_cast<std::size_t>(ref >> 40);
        const std::uint64_t ri = ref & ((1ULL << 40) - 1ULL);
        const shogi::SdataRecord& rec = reader->files[fi].data[ri];

        const bool mirror = (mirror_prob_pct > 0) &&
                            (static_cast<int>(reader->rng() % 100ULL) < mirror_prob_pct);
        const shogi::Color stm = rec.stm == 0 ? shogi::Color::Black : shogi::Color::White;
        const shogi::Color nstm = shogi::opposite(stm);

        stm_offsets[i] = stm_pos;
        int cnt = 0;
        shogi::decode_sdata_perspective(rec, stm, mirror, tmp_buf, cnt);
        if (stm_pos + cnt <= max_indices) {
            std::memcpy(stm_indices + stm_pos, tmp_buf, static_cast<std::size_t>(cnt) * sizeof(std::int32_t));
            stm_pos += cnt;
        }

        nstm_offsets[i] = nstm_pos;
        cnt = 0;
        shogi::decode_sdata_perspective(rec, nstm, mirror, tmp_buf, cnt);
        if (nstm_pos + cnt <= max_indices) {
            std::memcpy(nstm_indices + nstm_pos, tmp_buf, static_cast<std::size_t>(cnt) * sizeof(std::int32_t));
            nstm_pos += cnt;
        }

        buckets[i] = static_cast<std::int64_t>(shogi::sdata_v3_bucket(rec));
        scores[i] = static_cast<float>(rec.score_cp);
        wdls[i] = rec.wdl == 2 ? 1.0f : (rec.wdl == 1 ? 0.5f : 0.0f);
    }

    if (out_stm_len) *out_stm_len = stm_pos;
    if (out_nstm_len) *out_nstm_len = nstm_pos;
    return n;
}

// 既存 ABI を保った拡張版: 各サンプルの packed (file_idx << 40 | record_idx) も返す（RG/PINN サイドカー同期用）。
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
                               std::uint64_t* out_refs) {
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

}  // extern "C"
