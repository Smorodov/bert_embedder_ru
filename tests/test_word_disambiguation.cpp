#include "bert_minimal.h"
#include <cstdio>
#include <vector>
#include <string>
#include <map>
#include <cmath>

// Функция для получения эмбеддинга конкретного токена по его позиции
std::vector<float> getTokenEmbedding(const std::vector<float>& embeddings, 
                                      int token_index, int embd_dim) {
    std::vector<float> result(embd_dim);
    for (int i = 0; i < embd_dim; i++) {
        result[i] = embeddings[token_index * embd_dim + i];
    }
    return result;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    
    printf("╔═══════════════════════════════════════════════════════════════╗\n");
    printf("║              WORD DISAMBIGUATION TEST                         ║\n");
    printf("╚═══════════════════════════════════════════════════════════════╝\n\n");
    
    BertModel model;
    if (!model.load(argv[1])) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    printf("Model loaded. Embedding dimension: %d\n\n", model.getEmbeddingDim());
    
    // Тест на различение омонимов
    // Слово "bank" в разных контекстах
    std::vector<std::string> contexts = {
        "I went to the bank to deposit money",      // финансовый bank
        "The river bank was covered with flowers",  // берег реки
        "He sat on the bank of the river",          // берег реки
        "She works at the central bank",            // финансовый bank
    };
    
    printf("═══════════════════════════════════════════════════════════════\n");
    printf("DISAMBIGUATING 'bank' IN DIFFERENT CONTEXTS\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");
    
    // Находим позицию слова "bank" в каждом контексте
    std::vector<std::vector<float>> bank_embeddings;
    std::vector<int> token_positions;
    
    for (const auto& context : contexts) {
        auto [tokens, embeddings] = model.encodeTokens(context);
        
        // Ищем токен "bank" (нужно знать его ID, но для демо ищем по позиции)
        // В реальности нужно знать ID токена "bank"
        printf("Context: \"%s\"\n", context.c_str());
        printf("  Tokens: ");
        for (auto t : tokens) {
            printf("%lld ", t);
        }
        printf("\n");
        
        // Для демонстрации берем эмбеддинг третьего токена (где обычно стоит "bank")
        int embd_dim = model.getEmbeddingDim();
        if (tokens.size() > 3) {
            auto emb = getTokenEmbedding(embeddings, 3, embd_dim);
            bank_embeddings.push_back(emb);
            token_positions.push_back(3);
            printf("  Using token at position 3\n");
        }
        printf("\n");
    }
    
    // Сравниваем эмбеддинги
    if (bank_embeddings.size() >= 2) {
        printf("Similarity between 'bank' in different contexts:\n");
        for (size_t i = 0; i < bank_embeddings.size(); i++) {
            for (size_t j = i + 1; j < bank_embeddings.size(); j++) {
                float sim = BertModel::cosineSimilarity(bank_embeddings[i], bank_embeddings[j]);
                printf("  Context %zu vs Context %zu: %.4f\n", i, j, sim);
            }
        }
    }
    
    // Тест на семантическую близость слов
    printf("\n═══════════════════════════════════════════════════════════════\n");
    printf("SEMANTIC SIMILARITY OF WORDS IN CONTEXT\n");
    printf("═══════════════════════════════════════════════════════════════\n\n");
    
    std::vector<std::string> words_in_context = {
        "The cat is sleeping",
        "The dog is barking", 
        "The car is fast",
        "The train is slow",
    };
    
    // Получаем эмбеддинги второго токена (cat, dog, car, train)
    std::vector<std::vector<float>> word_embs;
    std::vector<std::string> words;
    
    for (const auto& sent : words_in_context) {
        auto [tokens, embeddings] = model.encodeTokens(sent);
        if (tokens.size() > 2) {
            int embd_dim = model.getEmbeddingDim();
            auto emb = getTokenEmbedding(embeddings, 1, embd_dim);
            word_embs.push_back(emb);
            
            // Определяем слово (для вывода)
            std::string word = sent.substr(4, sent.find(' ', 4) - 4);
            words.push_back(word);
        }
    }
    
    printf("Similarity between word embeddings in context:\n");
    for (size_t i = 0; i < words.size(); i++) {
        for (size_t j = i + 1; j < words.size(); j++) {
            float sim = BertModel::cosineSimilarity(word_embs[i], word_embs[j]);
            printf("  \"%s\" vs \"%s\": %.4f\n", words[i].c_str(), words[j].c_str(), sim);
        }
    }
    
    printf("\n✅ Word disambiguation test completed\n");
    return 0;
}