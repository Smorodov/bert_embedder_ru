#include "bert_minimal.h"
#include <cstdio>
#include <chrono>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    
    printf("=== Testing model loading ===\n");
    
    auto start = std::chrono::high_resolution_clock::now();
    struct bert_model * model = bert_load_model(argv[1], 4);
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - start);
    
    if (!model) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    printf("\n✅ Model loaded successfully in %lld ms\n", duration.count());
    printf("   Embedding dimension: %d\n", bert_n_embd(model));
    printf("   Number of layers: %d\n", bert_n_layer(model));
    printf("   Vocabulary size: %zu\n", model->token_to_id.size());
    
    bert_free_model(model);
    return 0;
}