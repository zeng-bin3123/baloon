#include <cstdio>
extern int uad_qsa_quant_parity_main();
int main(int argc, char** argv) {
    (void)argc;(void)argv;
    int rc=uad_qsa_quant_parity_main();
    std::printf("uad_parity: rc=%d\n",rc);
    return rc;
}
