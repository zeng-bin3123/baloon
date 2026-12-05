// src/baloon/weight_loader.hpp — shadow found via -Isrc before -Iinclude.
//
// Problem: include/baloon/safetensors_loader.hpp includes weight_loader.hpp and
// ALSO defines sf_group_norm_scale at line 934.  include/baloon/weight_loader.hpp
// (attn conversation) independently defines the same function.  Since
// safetensors_loader.hpp includes weight_loader.hpp before line 934, any TU that
// includes safetensors_loader.hpp sees the function defined twice → redefinition error.
//
// Fix: rename sf_group_norm_scale in weight_loader.hpp using a macro substitution
// before including the real header, then undef.  The macro renames the definition
// (and any weight_loader.hpp-internal calls, which still work because the macro
// is in force during the entire include).  After the include and undef,
// the name sf_group_norm_scale is free, so safetensors_loader.hpp's definition
// at line 934 compiles without conflict.
#pragma once
#define sf_group_norm_scale sf_group_norm_scale_wl_impl_
#include "../../include/baloon/weight_loader.hpp"
#undef sf_group_norm_scale

