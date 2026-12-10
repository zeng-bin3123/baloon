// serve_http_main.cpp - process entry point of the serve_http program: forwards to baloon::serve_api::main,
// the header-only main of include/baloon/serve_http.hpp (counterpart of the reference's serve/server.py main).
#include "baloon/serve_http.hpp"

int main(int argc, char** argv) { return baloon::serve_api::main(argc, argv); }
