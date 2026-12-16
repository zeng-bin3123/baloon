// gen_mb_impl.cpp — HOST-compiled (no CUDA) so /usr/bin/ld can find gen_mb_* symbols.
// generate_model.cu sets the function pointers via gen_mb_set_ptrs_ at static init.
// generate_driver.hpp inline model_backend functions call gen_mb_* C-linkage symbols here.
#include <cstddef>

// Function pointer table (populated by generate_model.cu static initializer)
static void(*s_load)(const char*, int)             = nullptr;
static void(*s_reset)()                            = nullptr;
static void(*s_fwd)(const int*, int, int, void*)   = nullptr;
static int (*s_vocab)()                            = nullptr;

extern "C" {

// Called by generate_model.cu's __attribute__((constructor)) to register implementations
void gen_mb_set_ptrs_(
    void(*load)(const char*, int),
    void(*reset)(),
    void(*fwd)(const int*, int, int, void*),
    int (*vocab)()
) {
    s_load  = load;
    s_reset = reset;
    s_fwd   = fwd;
    s_vocab = vocab;
}

// generate_driver.hpp inline functions call these (C linkage, /usr/bin/ld finds them here)
void gen_mb_load_(const char* dir, int maxctx) { if (s_load)  s_load(dir, maxctx); }
void gen_mb_reset_()                           { if (s_reset) s_reset(); }
void gen_mb_fwd_(const int* t, int n, int p, void* lv) { if (s_fwd) s_fwd(t, n, p, lv); }
int  gen_mb_vocab_()                           { return s_vocab ? s_vocab() : 0; }

} // extern "C"
