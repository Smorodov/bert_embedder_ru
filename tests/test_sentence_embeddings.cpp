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
    printf("║              SENTENCE EMBEDDINGS TEST                         ║\n");
    printf("╚═══════════════════════════════════════════════════════════════╝\n\n");
    
    BertModel model;
    if (!model.load(argv[1])) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    printf("Model loaded. Embedding dimension: %d\n\n", model.getEmbeddingDim());
    
    // Тестовые предложения
    std::vector<std::pair<std::string, std::string>> test_pairs = {
        {"hello world", "hello world"},
        {"hello world", "hi universe"},
        {"cat sits on mat", "dog runs in park"},
        {"I love programming", "Python is great for coding"},
        {"The weather is nice today", "It is raining outside"},
        {"machine learning is fascinating", "deep neural networks are powerful"},
    };
    
    printf("═══════════════════════════════════════════════════════════════\n");
    printf("COSINE SIMILARITY TESTS\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");
    
    for (const auto& pair : test_pairs) {
        auto start = std::chrono::high_resolution_clock::now();
        
        auto emb1 = model.encodeSentence(pair.first);
        auto emb2 = model.encodeSentence(pair.second);
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - start);
        
        float similarity = BertModel::cosineSimilarity(emb1, emb2);
        
        printf("  \"%s\"\n  vs \"%s\"\n", pair.first.c_str(), pair.second.c_str());
        printf("  → Cosine similarity: %.4f (time: %lld ms)\n\n", similarity, duration.count());
    }
    
    // Тест на различных предложениях
    printf("═══════════════════════════════════════════════════════════════\n");
    printf("SEMANTIC CLUSTERING TEST\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");
    
    std::vector<std::string> sentences = {
        "The cat is sleeping on the couch",
        "The dog is barking loudly",
        "Python is a programming language",
        "Java is also used for web development",
        "The sun is shining brightly",
        "It is a beautiful day outside",
    };
    
    std::vector<std::vector<float>> embeddings;
    for (const auto& sent : sentences) {
        embeddings.push_back(model.encodeSentence(sent));
    }
    
    printf("Similarity matrix:\n");
    printf("      ");
    for (size_t i = 0; i < sentences.size(); i++) {
        printf("  %2zu     ", i);
    }
    printf("\n");
    
    for (size_t i = 0; i < sentences.size(); i++) {
        printf("  %2zu  ", i);
        for (size_t j = 0; j < sentences.size(); j++) {
            float sim = BertModel::cosineSimilarity(embeddings[i], embeddings[j]);
            printf("%7.3f ", sim);
        }
        printf("\n");
    }
    
    printf("\n✅ Sentence embedding test completed\n");
    return 0;
}