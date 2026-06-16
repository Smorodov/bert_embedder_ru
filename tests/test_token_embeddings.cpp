#include "bert_minimal.h"
#include <cstdio>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    
    printf("╔═══════════════════════════════════════════════════════════════╗\n");
    printf("║                 TOKEN EMBEDDINGS TEST                         ║\n");
    printf("╚═══════════════════════════════════════════════════════════════╝\n\n");
    
    BertModel model;
    if (!model.load(argv[1])) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    printf("Model loaded. Embedding dimension: %d\n\n", model.getEmbeddingDim());
    
    std::vector<std::string> test_texts = {
        "hello world",
        "the cat sits on the mat",
        "I love programming in Python",
        "The weather is nice today",
    };
    
    for (const auto& text : test_texts) {
        printf("═══════════════════════════════════════════════════════════════\n");
        printf("Text: \"%s\"\n", text.c_str());
        printf("═══════════════════════════════════════════════════════════════\n");
        
        auto start = std::chrono::high_resolution_clock::now();
        auto [tokens, embeddings] = model.encodeTokens(text);
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - start);
        
        printf("Tokens (%zu): ", tokens.size());
        for (auto t : tokens) {
            printf("%lld ", t);
        }
        printf("\n");
        printf("Time: %lld ms\n", duration.count());
        
        // Выводим нормы для проверки L2 нормализации
        int n_embd = model.getEmbeddingDim();
        printf("\nToken embedding norms (should be ~1.0):\n");
        for (size_t i = 0; i < tokens.size() && i < 10; i++) {
            float norm = 0.0f;
            for (int j = 0; j < n_embd; j++) {
                norm += embeddings[i * n_embd + j] * embeddings[i * n_embd + j];
            }
            norm = std::sqrt(norm);
            printf("  token[%zu]: norm = %.6f, first 3 values: %.4f, %.4f, %.4f\n",
                   i, norm, embeddings[i * n_embd], embeddings[i * n_embd + 1], embeddings[i * n_embd + 2]);
        }
        printf("\n");
    }
    
    return 0;
}