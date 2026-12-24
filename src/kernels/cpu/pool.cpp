// [unit u0063babba8] reference-layout compilation unit; adapted from src/cpu/expert_pool.cpp (same algorithms, same invariants).
// expert_pool.cpp - CPU expert pool. Protocol: workers park; the host publishes a batch only when parked == n_workers
// (resetting head and done, bumping the epoch), waits for done == n_tasks and then for parked == n_workers again, so
// nobody can still claim from a finished batch when the next one is published.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include "baloon/kern_cpu_pool.hpp"
#include "baloon/cpu_native_expert.hpp"

#include <cstddef>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <set>
#include <string>
#include <utility>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace baloon {
namespace kern {

namespace {
#ifdef __linux__
thread_local bool g_saved = false;
thread_local cpu_set_t g_orig;

int read_int(const std::string& path, int dflt) {
    std::ifstream f(path);
    int v = dflt;
    if (f >> v) return v;
    return dflt;
}
#endif
}  // namespace

std::vector<int> physical_cores() {
    std::vector<int> out;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        std::set<std::pair<int, int>> seen;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &set)) continue;
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            const int core = read_int(base + "core_id", c), pkg = read_int(base + "physical_package_id", 0);
            if (seen.insert({pkg, core}).second) out.push_back(c);
        }
    }
#endif
    if (out.empty()) {
        const unsigned n = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < n; ++i) out.push_back((int)i);
    }
    return out;
}

std::vector<int> physical_cores(bool skip_first) {
    std::vector<int> c = physical_cores();
    if (skip_first && !c.empty()) c.erase(c.begin());   // the host keeps the first core
    return c;
}

static bool pin_this_thread(int cpu) {
#ifdef __linux__
    if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
    if (!g_saved) {
        if (pthread_getaffinity_np(pthread_self(), sizeof(g_orig), &g_orig) != 0) return false;
        g_saved = true;
    }
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    return pthread_setaffinity_np(pthread_self(), sizeof(s), &s) == 0;
#else
    (void)cpu;
    return false;
#endif
}

bool pin_current_thread(int cpu) { return pin_this_thread(cpu); }

void restore_thread_affinity() {
#ifdef __linux__
    if (g_saved) pthread_setaffinity_np(pthread_self(), sizeof(g_orig), &g_orig);
#endif
}

int64_t pin_current_thread_prev(int cpu) {
#ifdef __linux__
    if (cpu < 0 || cpu >= CPU_SETSIZE) return -1;
    cpu_set_t prev;
    if (pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) != 0) return -1;
    int64_t mask = 0;
    for (int c = 0; c < 63; ++c) if (CPU_ISSET(c, &prev)) mask |= (int64_t)1 << c;
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    if (pthread_setaffinity_np(pthread_self(), sizeof(s), &s) != 0) return -1;
    return mask;
#else
    (void)cpu;
    return -1;
#endif
}

void restore_thread_affinity(int64_t prev) {
    if (prev <= 0) return;   // -1 (refused pin) or an empty mask is never applied
#ifdef __linux__
    cpu_set_t s;
    CPU_ZERO(&s);
    for (int c = 0; c < 63; ++c) if ((prev >> c) & 1) CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
#endif
}

ExpertPool::ExpertPool(uint32_t requested, bool skip_first, bool host_works) : host_works_(host_works) {
    std::vector<int> cores = physical_cores(skip_first);   // reserveHost: exactly one core dropped
    nw_ = poolsched::pool_workers(requested, (uint32_t)cores.size());
    cpus_ = cores;
    for (uint32_t i = 0; i < nw_; ++i) th_.emplace_back([this, i] { worker(i); });
    std::unique_lock<std::mutex> lk(m_);
    cv_host_.wait(lk, [&] { return parked_.load() == nw_; });
}

ExpertPool::~ExpertPool() {  // (out of line: nfmt_ is complete here)
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : th_) t.join();
}

void ExpertPool::worker(uint32_t idx) {
    if (!cpus_.empty()) pin_this_thread(cpus_[idx % cpus_.size()]);
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(m_);
            parked_.fetch_add(1);
            cv_host_.notify_all();
            cv_work_.wait(lk, [&] { return stop_ || epoch_ != seen; });
            parked_.fetch_sub(1);
            if (stop_) return;
            seen = epoch_;
        }
        drain();
    }
}

void ExpertPool::drain() {
    const uint32_t n = ntasks_;
    for (;;) {
        const uint64_t i = head_.fetch_add(1);
        if (i >= n) break;                       // a claim is a task iff it is below the batch size
        exec(mode_, (uint32_t)i);
        if (done_.fetch_add(1) + 1 == n) {
            std::lock_guard<std::mutex> lk(m_);
            cv_host_.notify_all();
        }
    }
}

void ExpertPool::run_phase(uint32_t mode, uint32_t ntasks) {
    if (ntasks == 0) return;
    {
        std::unique_lock<std::mutex> lk(m_);
        cv_host_.wait(lk, [&] { return parked_.load() == nw_; });   // publish only when everyone is parked
        mode_ = mode;
        ntasks_ = ntasks;
        head_.store(0);
        done_.store(0);
        ++epoch_;
    }
    cv_work_.notify_all();
    if (host_works_) drain();
    std::unique_lock<std::mutex> lk(m_);
    cv_host_.wait(lk, [&] { return done_.load() == ntasks && parked_.load() == nw_; });
}

namespace {
inline uint32_t parts_for(uint32_t thr, uint32_t n) { return std::max<uint32_t>(1, (3 * thr + n - 1) / n); }
}

void ExpertPool::exec(uint32_t mode, uint32_t i) {
    switch (mode) {
        case 1: {   // whole expert
            const ExpertJob& j = jobs_[i];
            s2_expert_vnni(j.blob, j.x, j.out, *j.scratch);
            break;
        }
        case 2: case 3: {   // split: task i = expert e, part p
            const uint32_t e = i / parts_, p = i % parts_;
            const ExpertJob& j = jobs_[e];
            const uint32_t total = mode == 2 ? FF : H;
            const uint32_t r0 = (uint32_t)poolsched::row_start(total, parts_, p), r1 = (uint32_t)poolsched::row_start(total, parts_, p + 1);
            if (mode == 2) s2_expert_gu_rows(j.blob, j.scratch->x, r0, r1, j.scratch->act);
            else s2_expert_down_rows(j.blob, j.scratch->a, r0, r1, j.out);
            break;
        }
        case 5: case 6: {   // multi token: global row range across experts; route by type id (42 = Q2_0)
            const bool gu = mode == 5;
            uint64_t per = 0;
            // all jobs of a batch share the row count of the phase; take it from the first job
            const ExpertJobMulti& j0 = mjobs_[0];
            const bool q2 = !nfmt_;   // the S2 (fixed-shape Q2_0) batch, else a native layer
            per = q2 ? (gu ? FF : H) : (gu ? j0.n_ff : j0.n_embd);
            const uint64_t total = per * njobs_;
            const uint64_t g0 = poolsched::row_start(total, ntasks_, i), g1 = poolsched::row_start(total, ntasks_, i + 1);
            if (g0 >= g1) break;
            for (const auto& pc : poolsched::pieces(per, g0, g1)) {
                const ExpertJobMulti& j = mjobs_[pc.expert];
                const uint32_t r0 = (uint32_t)pc.r0, r1 = (uint32_t)pc.r1;
                if (q2) {
                    if (gu) s2_expert_gu_rows_multi(j.blob, j.scratch->x, j.nt, r0, r1, j.scratch->act);
                    else s2_expert_down_rows_multi(j.blob, j.scratch->a, j.nt, r0, r1, j.out, H);
                } else {
                    // native layer: each phase picks its kernel by its own type — the Q2_0 rows for a Q2_0 gate/up
                    // or down (type 42), the ggml/AVX-512 i-quant rows otherwise
                    NativeScratch& ns = ns_[pc.expert];
                    const NativeFmt& f = *nfmt_;
                    if (gu) native_gu_rows(f, j.gu_w, r0, r1, ns.xq.data(), j.nt, ns.act.data(), f.n_ff);
                    else native_detail::vec_dot_rows(f.d, j.d_w, f.d_row, f.n_ff, r0, r1, ns.hq.data(), j.nt, j.out, f.n_embd);
                }
            }
            break;
        }
        default: break;
    }
}

void ExpertPool::run(const ExpertJob* jobs, uint32_t n) {
    if (n == 0) return;
    jobs_ = jobs;
    njobs_ = n;
    run_phase(1, n);
}

bool ExpertPool::run_split(const ExpertJob* jobs, uint32_t n) {
    if (n == 0) return true;
    if (!poolsched::use_split(n, kMaxSplit, expert_oracle_q8_0_enabled(), nw_)) return false;
    jobs_ = jobs;
    njobs_ = n;
    parts_ = parts_for(threads(), n);
    for (uint32_t e = 0; e < n; ++e) act_quant_q8_1(jobs[e].x, H, jobs[e].scratch->x.q, jobs[e].scratch->x.d, jobs[e].scratch->x.hx);
    run_phase(2, n * parts_);
    for (uint32_t e = 0; e < n; ++e) act_quant_q8_1(jobs[e].scratch->act, FF, jobs[e].scratch->a.q, jobs[e].scratch->a.d, jobs[e].scratch->a.hx);
    run_phase(3, n * parts_);
    return true;
}

namespace {
// A native job's types: not the S2 pair (42, 42).
inline bool is_native(const ExpertJobMulti& j) { return !(j.gu_type == 42 && j.d_type == 42); }
}  // namespace

bool ExpertPool::multi_impl(const ExpertJobMulti* jobs, uint32_t n, bool native_only) {
    if (n == 0) return true;
    if (!poolsched::use_split(n, kMaxSplitMulti, expert_oracle_q8_0_enabled(), nw_)) return false;
    const bool native = is_native(jobs[0]);
    for (uint32_t e = 0; e < n; ++e) {   // a batch is homogeneous: S2 or one native format, same geometry
        const ExpertJobMulti& j = jobs[e];
        if (is_native(j) != native || j.nt == 0 || j.nt > MAXT) return false;
        if (native && (j.gu_type != jobs[0].gu_type || j.d_type != jobs[0].d_type || j.n_ff != jobs[0].n_ff ||
                       j.n_embd != jobs[0].n_embd || !j.gu_w || !j.d_w || !j.out))
            return false;
    }
    if (native_only && !native) return false;
    if (native) {
        NativeFmt f;
        if (!native_fmt((int)jobs[0].gu_type, (int)jobs[0].d_type, jobs[0].n_embd, jobs[0].n_ff, &f)) return false;
        if (!native_experts_available(f.gu_type, f.d_type, f.n_embd, f.n_ff)) return false;
        for (uint32_t e = 0; e < n; ++e)
            if (jobs[e].gu_row_bytes != f.gu_row || jobs[e].d_row_bytes != f.d_row) return false;
        nfmt_.reset(new NativeFmt(f));
    } else {
        nfmt_.reset();
    }
    mjobs_ = jobs;
    njobs_ = n;
    const uint32_t tasks = 3 * threads();
    if (!native) {
        for (uint32_t e = 0; e < n; ++e)
            for (uint32_t t = 0; t < jobs[e].nt; ++t)
                act_quant_q8_1(jobs[e].x + (size_t)t * H, H, jobs[e].scratch->x[t].q, jobs[e].scratch->x[t].d, jobs[e].scratch->x[t].hx);
        run_phase(5, tasks);
        for (uint32_t e = 0; e < n; ++e)
            for (uint32_t t = 0; t < jobs[e].nt; ++t)
                act_quant_q8_1(jobs[e].scratch->act[t], FF, jobs[e].scratch->a[t].q, jobs[e].scratch->a[t].d, jobs[e].scratch->a[t].hx);
        run_phase(6, tasks);
        return true;
    }
    const NativeFmt& f = *nfmt_;
    ns_.assign(n, NativeScratch{});
    for (uint32_t e = 0; e < n; ++e) {
        const ExpertJobMulti& j = jobs[e];
        ns_[e].xq.resize(native_detail::vec_bytes(f.gu_vec, f.n_embd, j.nt));
        ns_[e].hq.resize(native_detail::vec_bytes(f.d_vec, f.n_ff, j.nt));
        ns_[e].act.assign((size_t)j.nt * f.n_ff, 0.f);
        native_quant_act(f, j.x, j.nt, ns_[e].xq.data());
    }
    run_phase(5, tasks);
    for (uint32_t e = 0; e < n; ++e) native_quant_h(f, ns_[e].act.data(), jobs[e].nt, ns_[e].hq.data());
    run_phase(6, tasks);
    nfmt_.reset();
    return true;
}

bool ExpertPool::run_split_multi(const ExpertJobMulti* jobs, uint32_t n) { return multi_impl(jobs, n, false); }

bool ExpertPool::run_multi_any(const ExpertJobMulti* jobs, uint32_t n) {
    for (uint32_t e = 0; e < n; ++e)
        if (is_native(jobs[e]) || jobs[e].nt == 0 || jobs[e].nt > MAXT || !jobs[e].blob || !jobs[e].x || !jobs[e].out) return false;
    if (n == 0 || run_split_multi(jobs, n)) return true;
    // flatten: one job per (expert, token), in batches of kMaxSplit
    std::vector<ExpertJob> all;
    for (uint32_t e = 0; e < n; ++e)
        for (uint32_t t = 0; t < jobs[e].nt; ++t) {
            ExpertJob j;
            j.blob = jobs[e].blob; j.x = jobs[e].x + (size_t)t * H; j.out = jobs[e].out + (size_t)t * H;
            all.push_back(j);
        }
    flat_scr_.resize(kMaxSplit);
    for (size_t b0 = 0; b0 < all.size(); b0 += kMaxSplit) {
        const uint32_t nb = (uint32_t)std::min<size_t>(kMaxSplit, all.size() - b0);
        flat_.assign(all.begin() + b0, all.begin() + b0 + nb);
        for (uint32_t i = 0; i < nb; ++i) flat_[i].scratch = &flat_scr_[i];
        if (!run_split(flat_.data(), nb)) run(flat_.data(), nb);
    }
    return true;
}
bool ExpertPool::run_split_multi_native(const ExpertJobMulti* jobs, uint32_t n) {
    if (n <= kMaxSplitMulti) return multi_impl(jobs, n, true);
    // More native experts than one batch holds: validate every job up front (nothing runs unless all are acceptable),
    // then walk consecutive batches of at most kMaxSplitMulti.
    if (nw_ == 1 || expert_oracle_q8_0_enabled()) return false;
    for (uint32_t e = 0; e < n; ++e) {
        const ExpertJobMulti& j = jobs[e];
        if (!is_native(j) || j.gu_type != jobs[0].gu_type || j.d_type != jobs[0].d_type || j.nt == 0 || j.nt > MAXT) return false;
        if (j.n_ff != jobs[0].n_ff || j.n_embd != jobs[0].n_embd) return false;
    }
    for (uint32_t b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const uint32_t nb = n - b0 < kMaxSplitMulti ? n - b0 : kMaxSplitMulti;
        if (!multi_impl(jobs + b0, nb, true)) return false;
    }
    return true;
}

size_t ExpertPool::off_head() { return offsetof(ExpertPool, head_); }
size_t ExpertPool::off_done() { return offsetof(ExpertPool, done_); }
size_t ExpertPool::off_parked() { return offsetof(ExpertPool, parked_); }
size_t ExpertPool::off_epoch() { return offsetof(ExpertPool, epoch_); }
size_t ExpertPool::off_stop() { return offsetof(ExpertPool, stop_); }

}  // namespace kern
}  // namespace baloon
