#include "bert_minimal.h"
#include <cstdio>
#include <chrono>
#include <cmath>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [text]\n", argv[0]);
        fprintf(stderr, "Example: %s rubert-tiny2.gguf \"hello world\"\n", argv[0]);
        return 1;
    }
    
    printf("╔═══════════════════════════════════════════════════════════════╗\n");
    printf("║                    BERT Minimal Demo                          ║\n");
    printf("╚═══════════════════════════════════════════════════════════════╝\n\n");
    
    BertModel model;
    if (!model.load(argv[1])) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    printf("Model loaded!\n");
    printf("  Embedding dimension: %d\n", model.getEmbeddingDim());
    printf("  Number of layers: %d\n", model.getNumLayers());
    printf("  Vocabulary size: %zu\n\n", model.getVocabSize());
    
    const char * text = (argc >= 3) ? argv[2] : "hello world";
    
    printf("Text: \"%s\"\n\n", text);
    
    // Sentence embedding
    auto start = std::chrono::high_resolution_clock::now();
    auto sentence_emb = model.encodeSentence(text);
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - start);
    
    printf("Sentence embedding computed in %lld ms\n", duration.count());
    printf("  First 5 values: ");
    for (int i = 0; i < 5; i++) {
        printf("%.4f ", sentence_emb[i]);
    }
    printf("\n");
    
    // Token embeddings
    auto [tokens, token_embs] = model.encodeTokens(text);
    printf("\nToken embeddings (%zu tokens):\n", tokens.size());
    for (size_t i = 0; i < tokens.size() && i < 10; i++) {
        float norm = 0.0f;
        for (int j = 0; j < model.getEmbeddingDim(); j++) {
            norm += token_embs[i * model.getEmbeddingDim() + j] * 
                    token_embs[i * model.getEmbeddingDim() + j];
        }
        norm = std::sqrt(norm);
        printf("  token[%zu]: id=%lld, norm=%.4f\n", i, (long long)tokens[i], norm);
    }
    
    printf("\n✅ Demo completed\n");
    return 0;
}