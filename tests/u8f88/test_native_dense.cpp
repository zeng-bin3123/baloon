// test_native_dense.cpp - exercises DeviceFree, DevicePtr, Pending, eligible, NativeDense::{load,served_names,~}
// from src/core/native_dense.cpp port definitions.
#include "check.hpp"
#include "baloon/u11_native_dense.hpp"
#include <vector>
#include <string>

using namespace baloon::u11;
using namespace baloon::core;

// --- eligible: servable iff placed, engine_kind==1, dst_bytes>0 and even ---
void test_eligible() {
    WIndexRow r;
    r.placed = true; r.engine_kind = 1; r.dst_bytes = 100;
    CHECK(eligible(r));

    // not placed
    r.placed = false;
    CHECK(!eligible(r));
    r.placed = true;

    // wrong engine_kind
    r.engine_kind = 0;
    CHECK(!eligible(r));
    r.engine_kind = 1;

    // dst_bytes == 0
    r.dst_bytes = 0;
    CHECK(!eligible(r));

    // odd dst_bytes (not a whole number of 2-byte elements)
    r.dst_bytes = 101;
    CHECK(!eligible(r));

    // even and placed and kind==1 => ok
    r.dst_bytes = 1024;
    CHECK(eligible(r));
}

// --- DeviceFree: calling on nullptr does not crash ---
void test_device_free_null() {
    DeviceFree f;
    f(nullptr);  // should be a no-op
    CHECK(true);
}

// --- DevicePtr: unique_ptr with device deleter ---
void test_device_ptr() {
    // Default-constructed DevicePtr is null
    DevicePtr p;
    CHECK(p.get() == nullptr);
}

// --- Pending struct: stores upload metadata ---
void test_pending() {
    Pending p;
    p.name = "blk.0.attn_q"; p.rows = 128; p.cols = 256;
    CHECK(p.name == "blk.0.attn_q");
    CHECK(p.rows == 128);
    CHECK(p.cols == 256);
    CHECK(p.host == nullptr);
}

// --- NativeDense: construction and empty state ---
void test_native_dense_empty() {
    NativeDense nd;
    auto names = nd.served_names();
    CHECK(names.empty());
    CHECK(nd.resident_bytes() == 0);
}

// --- NativeDense::load with no host arena ---
void test_native_dense_no_arena() {
    NativeDense nd;
    WeightTable t;
    ShapeMap shapes;
    std::string err;
    CHECK(!nd.load(t, nullptr, shapes, 0, &err));
    CHECK(err == "no host arena");
}

// --- NativeDense destructor on empty (no crash) ---
void test_native_dense_destructor() {
    { NativeDense nd; }
    CHECK(true);
}

