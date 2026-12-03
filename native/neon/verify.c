/* Streams float32 observations and returns logits for one recurrent trajectory.
   The diagnostic binary files use the host float32 representation. */
#include "pico_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    pico_model_t model;
    pico_agent_t agent;
    float *obs;
    FILE *input, *output;
    int status = 0;
    size_t count = 0, n;
    if (argc != 5 || (strcmp(argv[2],"packed") && strcmp(argv[2],"fp32"))) {
        fprintf(stderr, "usage: verify MODEL packed|fp32 INPUT OUTPUT\n");
        return 2;
    }
    pico_mode_t mode = !strcmp(argv[2], "packed") ? PICO_MODE_PACKED : PICO_MODE_FP32;
    if (pico_load_file(argv[1], mode, 1, &model) != PICO_OK) return 3;
    if (pico_agent_init(&agent, &model) != PICO_OK) { pico_model_free(&model); return 4; }
    obs = malloc(model.in_dim * sizeof(float));
    input = fopen(argv[3], "rb");
    output = fopen(argv[4], "wb");
    if (!obs || !input || !output) status = 5;
    while (!status && (n=fread(obs,sizeof(float),model.in_dim,input)) != 0) {
        if (n != model.in_dim || pico_agent_step(&agent,obs,NULL) < 0 ||
            fwrite(agent.logits,sizeof(float),model.out_dim,output) != model.out_dim) status = 6;
        count++;
    }
    if (input) { if (ferror(input)) status = 7; fclose(input); }
    if (output && fclose(output)) status = 8;
    printf("%zu %zu %zu\n",count,pico_model_weight_bytes(&model),pico_agent_state_bytes(&agent));
    free(obs);
    pico_agent_free(&agent);
    pico_model_free(&model);
    return status;
}
