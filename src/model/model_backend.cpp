// model_backend.cpp - redeclares the extern "C" bridge functions; no second definitions.
// The inline model_backend functions in generate_driver.hpp call these directly.
// gen_mb_impl.cpp provides the definitions; generate_model.cu registers its implementations.
#include "baloon/generate_driver.hpp"

