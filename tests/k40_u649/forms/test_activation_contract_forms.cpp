// test_activation_contract_forms.cpp - every statement of the ActivationContract theory module on activation_contract_forms.hpp.
#include <random>
#include <vector>
#include "baloon/forms/activation_contract_forms.hpp"
#include "forms_check.hpp"
using namespace baloon::forms;

int main() {
    for (int c = 0; c <= 16; ++c) for (int w = 0; w < 2; ++w) {
        CHECK(act_of(true, c, w) == Act::native);                                   // actOf_native
        CHECK(act_of(false, c, w) != Act::native);                                  // actOf_not_native
        if (c == 2) CHECK(act_of(false, 2, w) == Act::q8_0);                        // actOf_s2
        if (c != 2) CHECK(act_of(false, c, true) == Act::q8k);                      // actOf_kquant
        CHECK(act_of(false, c, false) == Act::q8_0);                                // actOf_legacy
    }
    std::mt19937 g(6492);
    for (int it = 0; it < 200000; ++it) {
        PlaneSizes p{g() % 64, g() % 64, (g() % 3) ? 0u : g() % 64, 0}; p.bytes = p.codes + p.scales + p.offset + ((g() % 4) == 0 ? g() % 5 : 0);
        static const int kBits[4] = {2, 3, 4, 8}; const int bits = kBits[g() % 4]; const bool ho = g() % 2;
        if (planes_ok(p, bits, ho)) {
            CHECK(scales_start(p) == p.codes && offset_start(p) + p.offset == p.bytes);   // planes_tile
            CHECK(p.bytes > 0);                                                            // planes_nonempty
            CHECK(ho == (p.offset != 0));                                                  // planes_offset_iff
            std::vector<uint8_t> buf(p.bytes); PlanePtrs q;
            CHECK(plane_pointers(buf.data(), p, bits, ho, &q) && q.scales == buf.data() + p.codes);
        }
        if (p.codes + p.scales + p.offset != p.bytes) CHECK(!planes_ok(p, bits, ho));     // doubled_scales_rejected
    }
    PlaneSizes good{96, 12, 0, 108}, doubled{96, 24, 0, 108};                                // halves read as floats
    CHECK(planes_ok(good, 4, false) && !planes_ok(doubled, 4, false));
    for (int b : {2, 4, 8}) {
        CHECK(per_byte(b) == 8 / b);                                                       // perByte_eq
        for (int i = 0; i < 4096; ++i) {
            CHECK((i % per_byte(b)) * b < 8);                                              // shift_lt
            CHECK((i % per_byte(b)) * b + b <= 8);                                         // field_fits
        }
        for (int ne0 = per_byte(b); ne0 <= 512; ne0 += per_byte(b))
            for (int i = 0; i < ne0; ++i) CHECK(i / per_byte(b) < ne0 / per_byte(b));      // byte_in_row
        // embed_code reads back codes packed LSB-first at their field
        std::vector<uint32_t> codes(256); std::vector<uint8_t> row(256 / per_byte(b), 0);
        for (int i = 0; i < 256; ++i) { codes[i] = g() & ((1u << b) - 1); row[i / per_byte(b)] |= (uint8_t)(codes[i] << ((i % per_byte(b)) * b)); }
        for (int i = 0; i < 256; ++i) CHECK(embed_code(row.data(), (size_t)i, b) == codes[i]);
    }
    return forms_report("ActivationContract");
}
