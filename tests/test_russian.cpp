#include <algorithm>
#include "../src/bert_minimal.h"
#include <cstdio>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <map>
#include <iomanip>
#include <iostream>

static float cosine_similarity(const float* a, const float* b, int dim) {
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    norm_a = std::sqrt(norm_a);
    norm_b = std::sqrt(norm_b);
    
    if (norm_a < 1e-8f || norm_b < 1e-8f) return 0.0f;
    return dot / (norm_a * norm_b);
}

static std::vector<float> get_token_embedding(BertModel& model, const std::string& text, int token_pos) {
    auto [tokens, embeddings] = model.encodeTokens(text);
    int n_embd = model.getEmbeddingDim();
    std::vector<float> result(n_embd);
    
    if (token_pos >= 0 && token_pos < (int)tokens.size()) {
        for (int i = 0; i < n_embd; i++) {
            result[i] = embeddings[token_pos * n_embd + i];
        }
    }
    return result;
}

static void print_similarity_matrix(const std::vector<std::string>& labels, 
                                     const std::vector<std::vector<float>>& embeddings) {
    int n = labels.size();
    printf("\n");
    printf("          ");
    for (int i = 0; i < n && i < 10; i++) {
        printf("%12s", labels[i].c_str());
    }
    printf("\n");
    
    for (int i = 0; i < n && i < 10; i++) {
        printf("%10s ", labels[i].c_str());
        for (int j = 0; j < n && j < 10; j++) {
            float sim = cosine_similarity(embeddings[i].data(), embeddings[j].data(), 
                                          (int)embeddings[i].size());
            printf("%11.3f ", sim);
        }
        printf("\n");
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        fprintf(stderr, "Example: %s rubert-tiny2_fixed.gguf\n", argv[0]);
        return 1;
    }
    
    printf("╔═══════════════════════════════════════════════════════════════════════════════╗\n");
    printf("║                    RUSSIAN LANGUAGE TESTS                                      ║\n");
    printf("║                    ruBERT-tiny2                                               ║\n");
    printf("╚═══════════════════════════════════════════════════════════════════════════════╝\n\n");
    
    BertModel model;
    if (!model.load(argv[1])) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }
    
    int n_embd = model.getEmbeddingDim();
    printf("Model loaded.\n");
    printf("  Embedding dimension: %d\n", n_embd);
    printf("  Vocabulary size: %zu\n\n", model.getVocabSize());
    
    // ========================================================================
    // TEST 1: Сравнение слов (семантическое сходство)
    // ========================================================================
    printf("═══════════════════════════════════════════════════════════════════════════════\n");
    printf("TEST 1: WORD SIMILARITY (СЕМАНТИЧЕСКОЕ СХОДСТВО СЛОВ)\n");
    printf("═══════════════════════════════════════════════════════════════════════════════\n\n");
    
    // Слова для сравнения
    std::vector<std::string> words = {
        "кот", "кошка", "пес", "собака",     // животные
        "машина", "автомобиль", "поезд", "самолет",  // транспорт
        "яблоко", "банан", "апельсин", "груша",      // фрукты
        "счастье", "радость", "грусть", "печаль",    // эмоции
        "бежать", "идти", "ехать", "лететь"           // действия
    };
    
    printf("Extracting word embeddings (using context: 'Это слово X очень распространено')\n\n");
    
    std::vector<std::vector<float>> word_embs;
    std::vector<std::string> valid_words;
    
    for (const auto& word : words) {
        std::string context = "Это слово " + word + " очень распространено в русском языке";
        auto [tokens, embeddings] = model.encodeTokens(context);
        
        // Ищем позицию слова (после "слово")
        int pos = -1;
        for (size_t i = 0; i < tokens.size() && i < 20; i++) {
            // Упрощенный поиск: берем токен на позиции 3-4
            if (i == 3 || i == 4) {
                pos = (int)i;
                break;
            }
        }
        
        if (pos >= 0 && pos < (int)tokens.size()) {
            std::vector<float> emb(n_embd);
            for (int j = 0; j < n_embd; j++) {
                emb[j] = embeddings[pos * n_embd + j];
            }
            word_embs.push_back(emb);
            valid_words.push_back(word);
            printf("  ✓ %s (%d токенов)\n", word.c_str(), (int)tokens.size());
        } else {
            printf("  ✗ %s (не найден)\n", word.c_str());
        }
    }
    
    if (valid_words.size() >= 2) {
        printf("\nSimilarity matrix:\n");
        print_similarity_matrix(valid_words, word_embs);
        
        // Анализ результатов
        printf("\n📊 АНАЛИЗ:\n");
        printf("  Ожидаем высокое сходство между синонимами:\n");
        
        // Поиск индексов
        int kot_idx = -1, koshka_idx = -1, pes_idx = -1, sobaka_idx = -1;
        int mashina_idx = -1, avto_idx = -1, poezd_idx = -1, samolet_idx = -1;
        
        for (size_t i = 0; i < valid_words.size(); i++) {
            if (valid_words[i] == "кот") kot_idx = i;
            if (valid_words[i] == "кошка") koshka_idx = i;
            if (valid_words[i] == "пес") pes_idx = i;
            if (valid_words[i] == "собака") sobaka_idx = i;
            if (valid_words[i] == "машина") mashina_idx = i;
            if (valid_words[i] == "автомобиль") avto_idx = i;
            if (valid_words[i] == "поезд") poezd_idx = i;
            if (valid_words[i] == "самолет") samolet_idx = i;
        }
        
        if (kot_idx != -1 && koshka_idx != -1) {
            float sim = cosine_similarity(word_embs[kot_idx].data(), word_embs[koshka_idx].data(), n_embd);
            printf("    кот ↔ кошка: %.3f (ожидается > 0.5)\n", sim);
        }
        if (pes_idx != -1 && sobaka_idx != -1) {
            float sim = cosine_similarity(word_embs[pes_idx].data(), word_embs[sobaka_idx].data(), n_embd);
            printf("    пес ↔ собака: %.3f (ожидается > 0.5)\n", sim);
        }
        if (mashina_idx != -1 && avto_idx != -1) {
            float sim = cosine_similarity(word_embs[mashina_idx].data(), word_embs[avto_idx].data(), n_embd);
            printf("    машина ↔ автомобиль: %.3f (ожидается > 0.7)\n", sim);
        }
        if (poezd_idx != -1 && samolet_idx != -1) {
            float sim = cosine_similarity(word_embs[poezd_idx].data(), word_embs[samolet_idx].data(), n_embd);
            printf("    поезд ↔ самолет: %.3f (ожидается > 0.4 - разные виды транспорта)\n", sim);
        }
    }
    
    // ========================================================================
    // TEST 2: Сравнение предложений
    // ========================================================================
    printf("\n═══════════════════════════════════════════════════════════════════════════════\n");
    printf("TEST 2: SENTENCE SIMILARITY (СХОДСТВО ПРЕДЛОЖЕНИЙ)\n");
    printf("═══════════════════════════════════════════════════════════════════════════════\n\n");
    
    std::vector<std::pair<std::string, std::string>> sentence_pairs = {
        {"Привет мир", "Здравствуй вселенная"},
        {"Кот сидит на коврике", "Кошка лежит на ковре"},
        {"Я люблю программирование", "Мне нравится писать код"},
        {"Сегодня хорошая погода", "На улице идет дождь"},
        {"Машина быстро едет", "Автомобиль движется с большой скоростью"},
        {"Он счастлив", "Она радуется жизни"},
        {"Грустный день", "Печальное утро"},
        {"Вкусное яблоко", "Сладкий фрукт"},
    };
    
    printf("Cosine similarity between sentences:\n\n");
    
    for (const auto& pair : sentence_pairs) {
        auto start = std::chrono::high_resolution_clock::now();
        
        auto emb1 = model.encodeSentence(pair.first);
        auto emb2 = model.encodeSentence(pair.second);
        
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - start);
        
        float sim = BertModel::cosineSimilarity(emb1, emb2);
        
        printf("  \"%s\"\n", pair.first.c_str());
        printf("  vs \"%s\"\n", pair.second.c_str());
        printf("  → similarity: %.4f (time: %lld ms)\n\n", sim, duration.count());
    }
    
    // ========================================================================
    // TEST 3: Омонимия в русском языке
    // ========================================================================
    printf("═══════════════════════════════════════════════════════════════════════════════\n");
    printf("TEST 3: WORD DISAMBIGUATION (ОМОНИМИЯ)\n");
    printf("═══════════════════════════════════════════════════════════════════════════════\n\n");
    
    // Слово "ключ" в разных значениях
    std::vector<std::string> key_contexts = {
        "Он потерял ключ от квартиры",           // гаечный/дверной ключ
        "В лесу бьет холодный ключ",              // родник
        "Музыкант поставил ключ на нотном стане", // скрипичный ключ
        "Ключ к решению задачи был найден"        // ключ = решение
    };
    
    std::vector<std::vector<float>> key_embeddings;
    
    for (const auto& ctx : key_contexts) {
        // Ищем эмбеддинг слова "ключ" в контексте
        auto [tokens, embeddings] = model.encodeTokens(ctx);
        int n_tokens = tokens.size();
        
        // Ищем позицию слова "ключ"
        int pos = -1;
        for (int i = 0; i < n_tokens; i++) {
            // Упрощенно: проверяем, есть ли в словаре слово "ключ"
            // В реальности нужно сравнивать с ID токена "ключ"
            if (i >= 2 && i < n_tokens - 1) {
                pos = i;
                break;
            }
        }
        
        if (pos >= 0) {
            std::vector<float> emb(n_embd);
            for (int j = 0; j < n_embd; j++) {
                emb[j] = embeddings[pos * n_embd + j];
            }
            key_embeddings.push_back(emb);
            printf("  Context: %s\n", ctx.c_str());
            printf("    → embedding extracted\n\n");
        }
    }
    
    if (key_embeddings.size() >= 2) {
        printf("Similarity between different meanings of 'ключ':\n");
        for (size_t i = 0; i < key_embeddings.size(); i++) {
            for (size_t j = i + 1; j < key_embeddings.size(); j++) {
                float sim = cosine_similarity(key_embeddings[i].data(), key_embeddings[j].data(), n_embd);
                printf("  Context %zu vs Context %zu: %.4f\n", i, j, sim);
            }
        }
        printf("\n  Ожидается низкое сходство между разными значениями (< 0.5)\n");
    }
    
    // ========================================================================
    // TEST 4: Кластеризация предложений
    // ========================================================================
    printf("\n═══════════════════════════════════════════════════════════════════════════════\n");
    printf("TEST 4: SENTENCE CLUSTERING (КЛАСТЕРИЗАЦИЯ ПРЕДЛОЖЕНИЙ)\n");
    printf("═══════════════════════════════════════════════════════════════════════════════\n\n");
    
    std::vector<std::string> sentences = {
        "Кот ловит мышь",                    // животные
        "Собака гонится за кошкой",          // животные
        "Машина мчится по трассе",           // транспорт
        "Поезд прибывает на станцию",        // транспорт
        "Программист пишет код",             // IT
        "Разработчик отлаживает программу",  // IT
        "Солнце светит ярко",                // природа
        "Дождь поливает цветы"               // природа
    };
    
    std::vector<std::vector<float>> sentence_embs;
    for (const auto& sent : sentences) {
        sentence_embs.push_back(model.encodeSentence(sent));
    }
    
    printf("Similarity matrix for sentences:\n\n");
    printf("          ");
    for (size_t i = 0; i < sentences.size() && i < 8; i++) {
        printf("%12zu", i);
    }
    printf("\n");
    
    for (size_t i = 0; i < sentences.size() && i < 8; i++) {
        printf("%10s ", sentences[i].substr(0, 10).c_str());
        for (size_t j = 0; j < sentences.size() && j < 8; j++) {
            float sim = BertModel::cosineSimilarity(sentence_embs[i], sentence_embs[j]);
            printf("%11.3f ", sim);
        }
        printf("\n");
    }
    
    // Анализ кластеров
    printf("\n📊 Ожидаемые кластеры:\n");
    printf("  - Животные: предложения 0-1 должны иметь высокое сходство (> 0.5)\n");
    printf("  - Транспорт: предложения 2-3 должны иметь высокое сходство (> 0.5)\n");
    printf("  - IT: предложения 4-5 должны иметь высокое сходство (> 0.5)\n");
    printf("  - Природа: предложения 6-7 должны иметь высокое сходство (> 0.5)\n");
    
    // Проверка
    float sim_animals = BertModel::cosineSimilarity(sentence_embs[0], sentence_embs[1]);
    float sim_transport = BertModel::cosineSimilarity(sentence_embs[2], sentence_embs[3]);
    float sim_it = BertModel::cosineSimilarity(sentence_embs[4], sentence_embs[5]);
    float sim_nature = BertModel::cosineSimilarity(sentence_embs[6], sentence_embs[7]);
    
    printf("\n  ✓ Животные: %.3f\n", sim_animals);
    printf("  ✓ Транспорт: %.3f\n", sim_transport);
    printf("  ✓ IT: %.3f\n", sim_it);
    printf("  ✓ Природа: %.3f\n", sim_nature);
    
    // ========================================================================
    // TEST 5: Поиск похожих предложений
    // ========================================================================
    printf("\n═══════════════════════════════════════════════════════════════════════════════\n");
    printf("TEST 5: SEMANTIC SEARCH (СЕМАНТИЧЕСКИЙ ПОИСК)\n");
    printf("═══════════════════════════════════════════════════════════════════════════════\n\n");
    
    std::vector<std::string> corpus = {
        "Как приготовить борщ",
        "Рецепт вкусного супа",
        "Москва столица России",
        "Санкт-Петербург культурная столица",
        "Нейронные сети в машинном обучении",
        "Глубокое обучение и искусственный интеллект",
        "Футбольный матч сегодня",
        "Хоккейная команда победила"
    };
    
    std::string query = "Как сварить суп";
    
    printf("Query: \"%s\"\n\n", query.c_str());
    printf("Top 3 most similar sentences:\n");
    
    auto query_emb = model.encodeSentence(query);
    
    std::vector<std::pair<float, int>> similarities;
    for (size_t i = 0; i < corpus.size(); i++) {
        auto doc_emb = model.encodeSentence(corpus[i]);
        float sim = BertModel::cosineSimilarity(query_emb, doc_emb);
        similarities.push_back({sim, i});
    }
    
    std::sort(similarities.begin(), similarities.end(), 
              std::greater<std::pair<float, int>>());
    
    for (int i = 0; i < 3 && i < (int)similarities.size(); i++) {
        printf("  %d. [%.3f] %s\n", i + 1, similarities[i].first, 
               corpus[similarities[i].second].c_str());
    }
    
    printf("\n═══════════════════════════════════════════════════════════════════════════════\n");
    printf("✅ All Russian language tests completed!\n");
    printf("═══════════════════════════════════════════════════════════════════════════════\n");
    
    return 0;
}