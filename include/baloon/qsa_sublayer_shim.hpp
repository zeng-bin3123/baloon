// qsa_sublayer_shim.hpp — force-include shim for qsa_sublayer_parity.cpp.
// build.sh compiles it with -include baloon/qsa_sublayer_shim.hpp so the .cpp
// gets <vector>, the geometry constants, and the ql:: namespace alias regardless
// of which version of qsa_sublayer_parity.cpp is in the tree.
#pragma once
#include <vector>
#include "baloon/qsa_layer_geometry.hpp"
// ql is already defined by qsa_layer_geometry.hpp as namespace ql = baloon::kg::qsa_layer.
// Re-declaring to the same namespace is valid C++ and harmless if the .cpp also declares it.
namespace ql = baloon::kg::qsa_layer;
