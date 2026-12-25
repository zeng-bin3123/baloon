// src/core/weights.cpp - the dense weights, loaded into the arena in ENGINE form (port of the reference weights.cpp).
// index.txt: a "# align A pool P tensors N" header and one 19-field row per tensor.  Every tensor streams through two
// staging buffers in CHUNK-byte source rounds and is converted plane by plane on the way to the arena: copy, the bf16
// high half of an f32 container, a real f32 -> f16 rounding, and the exact fp16 -> f32 widening of a scale plane.
#include "baloon/core_weights.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "baloon/f16_conversion.hpp"

namespace baloon {
namespace core {
namespace dense {
namespace {

constexpr uint64_t CHUNK = kChunk;   // 8 MiB of SOURCE per staging round

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct IndexRow {
    std::string name;
    int file = 0;
    WeightKind kind = WeightKind::Verbatim;
    unsigned long long src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0;
    long long ne0 = 0, ne1 = 0;
    int code_bits = 0, code_bias = 0, group_elems = 0, codebook = 0, has_offset = 0;
    unsigned long long codes_bytes = 0, scales_bytes = 0, offset_bytes = 0;
    int scales_fp16 = 0;
    int act_kind = 0;
    bool raw16 = false;              // already 16-bit in the file (index kinds 4 / 5)
};

enum class Conv : int {
    Copy = 0,       // the bytes are already the engine form
    Bf16High = 1,   // f32 container holding a bf16 value: take the high 16 bits
    ToF16 = 2,      // f32 container holding an f16 value: a real round-to-nearest-even conversion
    WidenF16 = 3,   // fp16 bits to be held as f32: exact
};

struct Seg {
    uint64_t src_off = 0;    // relative to the row's src_off
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;    // relative to the row's dst_off
    uint64_t dst_bytes = 0;
    Conv conv = Conv::Copy;
};

const char* file_name(int id) {
    switch (id) {
        case 0: return "dense.bin";
        case 1: return "embd.bin";
        case 2: return "experts.bin";
        case 3: return "extra.bin";
        default: return nullptr;
    }
}

bool read_at(std::FILE* f, uint64_t off, void* dst, size_t n, std::string& err, const char* what) {
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { err = std::string(what) + ": seek failed"; return false; }
    if (std::fread(dst, 1, n, f) != n) { err = std::string(what) + ": short read"; return false; }
    return true;
}

WeightRef ref_of(const IndexRow& r) {
    WeightRef wr;
    wr.bytes = r.dst_bytes;
    wr.ne0 = r.ne0;
    wr.ne1 = r.ne1;
    wr.elements = r.ne0 * (r.ne1 > 0 ? r.ne1 : 1);
    wr.kind = r.kind;
    wr.code_bits = r.code_bits;
    wr.code_bias = r.code_bias;
    wr.group_elems = r.group_elems;
    wr.codebook_iq4nl = r.codebook != 0;
    wr.has_offset = r.has_offset != 0;
    wr.codes_bytes = r.codes_bytes;
    wr.scales_bytes = r.scales_bytes;
    wr.offset_bytes = r.offset_bytes;
    wr.src_off = r.src_off;
    wr.src_bytes = r.src_bytes;
    wr.file_id = r.file;
    wr.scales_fp16 = r.scales_fp16 != 0;
    wr.act_kind = r.act_kind;
    return wr;
}

}  // namespace

// The arena the index needs: the header's pool, or with a skip set the compact total of the kept rows at the index
// alignment - the same placement load uses.
bool WeightTable::pool_bytes(const std::string& pack_dir, uint64_t& out, std::string& err, const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char line[1024];
    out = 0;
    uint64_t pool = 0, compact = 0;
    int align = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, tensors = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &tensors) == 3) { pool = p; align = a; }
            continue;
        }
        if (skip == nullptr) continue;
        char name[256] = {0};
        unsigned long long dst_bytes = 0, dummy = 0;
        int i1 = 0, i2 = 0;
        if (std::sscanf(line, "%255s %d %d %llu %llu %llu %llu", name, &i1, &i2, &dummy, &dummy, &dummy, &dst_bytes) != 7)
            continue;
        if (skip->count(name)) continue;
        const uint64_t a = align > 0 ? (uint64_t)align : 256;
        compact += (dst_bytes + a - 1) / a * a;
    }
    std::fclose(f);
    if (pool == 0) { err = "no '# align ... pool ...' header in " + path; return false; }
    out = skip ? compact : pool;
    return true;
}

bool WeightTable::load(const std::string& pack_dir, void* arena_base, uint64_t arena_bytes, std::string& err,
                       const std::set<std::string>* skip) {
    const std::string path = pack_dir + "/index.txt";
    std::FILE* idx = std::fopen(path.c_str(), "rb");
    if (!idx) { err = "cannot open " + path + " (run tools/pack_index.py)"; return false; }
    uint64_t pool = 0;
    int align = 0;
    std::vector<IndexRow> rows;
    char line[1024];
    while (std::fgets(line, sizeof line, idx)) {
        if (line[0] == '#') {
            unsigned long long p = 0;
            int a = 0, t = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &a, &p, &t) == 3) { pool = p; align = a; }
            continue;
        }
        IndexRow r;
        char name[256] = {0};
        int kind = 0;
        // a row parses only with all 19 fields; anything else refuses the whole load
        const int n = std::sscanf(line, "%255s %d %d %llu %llu %llu %llu %lld %lld %d %d %d %d %d %llu %llu %llu %d %d",
                                  name, &r.file, &kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes, &r.ne0, &r.ne1,
                                  &r.code_bits, &r.code_bias, &r.group_elems, &r.codebook, &r.has_offset, &r.codes_bytes,
                                  &r.scales_bytes, &r.offset_bytes, &r.scales_fp16, &r.act_kind);
        if (n != 19) {
            err = "index.txt: could not parse a row (" + std::to_string(n) + " of 19 fields)";
            std::fclose(idx);
            return false;
        }
        r.name = name;
        // kinds 4 (BF16) and 5 (F16) are already 16-bit: engine kinds 1 and 3, copied
        if (kind == 4 || kind == 5) {
            r.raw16 = true;
            kind = kind == 4 ? (int)WeightKind::Bf16InF32 : (int)WeightKind::F16InF32;
        }
        r.kind = (WeightKind)kind;
        rows.push_back(r);
    }
    std::fclose(idx);
    if (pool == 0 || rows.empty()) { err = "index.txt has no header or no rows"; return false; }
    // a skip set re-places the kept rows in index order at the index alignment; skipped rows get no bytes
    std::vector<bool> skipped(rows.size(), false);
    if (skip != nullptr) {
        const uint64_t a = align > 0 ? (uint64_t)align : 256;
        uint64_t at = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            if (skip->count(rows[i].name)) { skipped[i] = true; continue; }
            rows[i].dst_off = at;
            at += (rows[i].dst_bytes + a - 1) / a * a;
        }
        pool = at;
    }
    if (arena_bytes < pool) {
        err = "arena is " + std::to_string(arena_bytes) + " B but the index needs " + std::to_string(pool);
        return false;
    }
    // two staging buffers: CHUNK of source, 2*CHUNK of output because widening doubles
    std::vector<uint8_t> stage_in_buf((size_t)CHUNK), stage_out_buf((size_t)CHUNK * 2);
    uint8_t* stage_in = stage_in_buf.data();
    uint8_t* stage_out = stage_out_buf.data();
    uint8_t* dst_base = (uint8_t*)arena_base;
    std::FILE* cur = nullptr;
    int cur_file = -1;
    auto close_cur = [&] { if (cur) std::fclose(cur); cur = nullptr; };
    table_.clear();
    report_ = LoadReport{};
    const double t_read0 = now_ms();
    double upload_ms = 0;
    for (size_t row_i = 0; row_i < rows.size(); ++row_i) {
        const IndexRow& r = rows[row_i];
        if (skipped[row_i]) {                      // metadata only
            WeightRef wr = ref_of(r);
            wr.data = nullptr;
            wr.resident = false;
            table_[r.name] = wr;
            ++report_.tensors;
            continue;
        }
        if (r.code_bits != 0 && r.dst_bytes == 0) {
            err = r.name + ": this pack holds the tensor only in its GGUF form (run with --native SHARD1)";
            close_cur();
            return false;
        }
        if (r.file != cur_file) {
            close_cur();
            const char* fn = file_name(r.file);
            const std::string p = pack_dir + "/" + (fn ? fn : "?");
            cur = std::fopen(p.c_str(), "rb");
            if (!cur) { err = "cannot open " + p; return false; }
            cur_file = r.file;
        }
        // a quantized tensor is codes | scales | optional offset, contiguous; an fp16 scale plane is half its arena
        // size and is widened; a promoted tensor is 4 B/element in and 2 B/element out
        Seg segs[3];
        int n_segs = 0;
        bool bad = false;
        uint64_t sum_src = 0, sum_dst = 0;
        if (r.codes_bytes != 0) {
            segs[n_segs++] = Seg{0, r.codes_bytes, 0, r.codes_bytes, Conv::Copy};
            if (r.scales_bytes) {
                const uint64_t src_scale_bytes = r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes;
                if (r.scales_fp16 && (r.scales_bytes % 2 || src_scale_bytes * 2 != r.scales_bytes)) {
                    err = r.name + ": an fp16 scale plane of an odd byte count";
                    bad = true;
                }
                segs[n_segs++] = Seg{r.codes_bytes, src_scale_bytes, r.codes_bytes, r.scales_bytes,
                                     r.scales_fp16 ? Conv::WidenF16 : Conv::Copy};
            }
            if (r.offset_bytes) {
                const uint64_t after = r.codes_bytes + (r.scales_fp16 ? r.scales_bytes / 2 : r.scales_bytes);
                segs[n_segs++] = Seg{after, r.offset_bytes, r.codes_bytes + r.scales_bytes, r.offset_bytes, Conv::Copy};
            }
        } else {
            Conv c = Conv::Copy;
            if (r.raw16) c = Conv::Copy;
            else if (r.kind == WeightKind::Bf16InF32) c = Conv::Bf16High;
            else if (r.kind == WeightKind::F16InF32) c = Conv::ToF16;
            const uint64_t elems = (uint64_t)r.ne0 * (uint64_t)(r.ne1 > 0 ? r.ne1 : 1);
            if (c != Conv::Copy && (r.src_bytes != elems * 4 || r.dst_bytes != elems * 2)) {
                char buf[320];
                std::snprintf(buf, sizeof buf, "%s: a promoted tensor of %llu elements is %llu B in and %llu B out, not %llu/%llu",
                              r.name.c_str(), (unsigned long long)elems, r.src_bytes, r.dst_bytes,
                              (unsigned long long)(elems * 4), (unsigned long long)(elems * 2));
                err = buf;
                bad = true;
            }
            segs[n_segs++] = Seg{0, r.src_bytes, 0, r.dst_bytes, c};
        }
        for (int i = 0; i < n_segs; ++i) { sum_src += segs[i].src_bytes; sum_dst += segs[i].dst_bytes; }
        // the segment list must cover both recorded totals
        if (!bad && (sum_src != r.src_bytes || sum_dst != r.dst_bytes)) {
            char buf[360];
            std::snprintf(buf, sizeof buf, "%s: the segments cover %llu/%llu B but the index says %llu/%llu",
                          r.name.c_str(), (unsigned long long)sum_src, (unsigned long long)sum_dst, r.src_bytes, r.dst_bytes);
            err = buf;
            bad = true;
        }
        if (bad) { close_cur(); return false; }
        for (int si = 0; si < n_segs; ++si) {
            const Seg& s = segs[si];
            const bool widening = (s.conv == Conv::WidenF16);
            if (widening && (s.src_bytes & 1ull)) {
                err = r.name + ": an fp16 plane with an odd source byte count";
                close_cur();
                return false;
            }
            uint64_t done = 0;
            while (done < s.src_bytes) {
                uint64_t n = std::min(CHUNK, s.src_bytes - done);   // at most CHUNK source bytes
                if (widening && (n & 1ull)) {                        // never split an fp16 element
                    if (n == 1) { err = r.name + ": an fp16 plane ending on a half element"; close_cur(); return false; }
                    n -= 1;
                }
                if (!read_at(cur, r.src_off + s.src_off + done, stage_in, (size_t)n, err, r.name.c_str())) {
                    close_cur();
                    return false;
                }
                const uint8_t* src = stage_in;
                const void* host_src = src;
                uint64_t out_bytes = n;
                uint64_t out_at = s.dst_off + done;                  // lands right after the previous chunk's output
                switch (s.conv) {
                    case Conv::Copy:
                        break;
                    case Conv::Bf16High: {
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint32_t v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = (uint16_t)(v >> 16);  // exactly the high 16 bits of the f32 image
                            std::memcpy(stage_out + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::ToF16: {
                        const uint64_t elems = n / 4;
                        out_bytes = elems * 2;
                        for (uint64_t i = 0; i < elems; ++i) {
                            float v;
                            std::memcpy(&v, src + i * 4, 4);
                            const uint16_t h = f16::float_to_half(v);
                            std::memcpy(stage_out + i * 2, &h, 2);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done / 2;
                        break;
                    }
                    case Conv::WidenF16: {
                        const uint64_t elems = n / 2;
                        out_bytes = elems * 4;
                        for (uint64_t i = 0; i < elems; ++i) {
                            uint16_t h;
                            std::memcpy(&h, src + i * 2, 2);
                            const float f = f16::half_to_float(h);    // exact
                            std::memcpy(stage_out + i * 4, &f, 4);
                        }
                        host_src = stage_out;
                        out_at = s.dst_off + done * 2;
                        break;
                    }
                }
                const double u0 = now_ms();
                std::memcpy(dst_base + r.dst_off + out_at, host_src, (size_t)out_bytes);   // the H2D upload
                upload_ms += now_ms() - u0;
                done += n;
            }
        }
        WeightRef wr = ref_of(r);
        wr.data = dst_base + r.dst_off;
        table_[r.name] = wr;
        ++report_.tensors;
        if ((r.kind == WeightKind::Bf16InF32 || r.kind == WeightKind::F16InF32) && !r.raw16) {
            ++report_.re_rounded;
            report_.bytes_saved += r.src_bytes - r.dst_bytes;
        }
    }
    close_cur();
    report_.arena_bytes = pool;
    report_.read_ms = now_ms() - t_read0 - upload_ms;
    report_.upload_ms = upload_ms;
    return true;
}

const WeightRef* WeightTable::find(const std::string& name) const {
    const auto it = table_.find(name);
    return it == table_.end() ? nullptr : &it->second;
}

}  // namespace dense
}  // namespace core
}  // namespace baloon
