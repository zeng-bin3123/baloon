// ple_block.cu - the PLE block implementation lives in src/kernels/cuda/ple.cu.
// This file is intentionally empty; it existed as an #include redirect that
// created duplicate symbol definitions when both src/cu/ and src/kernels/cuda/
// were compiled. The library symbols (ple_block, ple_history_advance, etc.)
// are provided by the ple.cu object.
