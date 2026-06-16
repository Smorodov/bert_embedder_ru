#ifndef BERT_MINIMAL_H
#define BERT_MINIMAL_H

#include "ggml.h"
#include "ggml-backend.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <memory>
#include <cmath>

// Константы
constexpr size_t DEFAULT_BUFFER_SIZE_MB = 800;
constexpr size_t EXTRA_BUFFER_MB = 100;
constexpr float LAYER_NORM_EPS = 1e-5f;
constexpr float L2_NORM_EPS = 1e-8f;

struct bert_hparams {
    int32_t n_vocab = 83828;
    int32_t n_max_tokens = 2048;
    int32_t n_embd = 312;
    int32_t n_intermediate = 600;
    int32_t n_head = 12;
    int32_t n_layer = 3;
    int32_t n_type_vocab = 2;
    int32_t f16 = 0;
    float eps = LAYER_NORM_EPS;
    int32_t cls_token_id = 2;
    int32_t sep_token_id = 3;
    int32_t unk_token_id = 1;
    int32_t pad_token_id = 0;
};

struct bert_layer {
    struct ggml_tensor * q_w = nullptr, * q_b = nullptr;
    struct ggml_tensor * k_w = nullptr, * k_b = nullptr;
    struct ggml_tensor * v_w = nullptr, * v_b = nullptr;
    struct ggml_tensor * o_w = nullptr, * o_b = nullptr;
    struct ggml_tensor * ln_att_w = nullptr, * ln_att_b = nullptr;
    struct ggml_tensor * ff_i_w = nullptr, * ff_i_b = nullptr;
    struct ggml_tensor * ff_o_w = nullptr, * ff_o_b = nullptr;
    struct ggml_tensor * ln_out_w = nullptr, * ln_out_b = nullptr;
};

struct bert_model {
    struct ggml_context * ctx = nullptr;
    bert_hparams hparams;
    std::unordered_map<std::string, int64_t> token_to_id;
    
    struct ggml_tensor * tok_embeddings = nullptr;
    struct ggml_tensor * pos_embeddings = nullptr;
    struct ggml_tensor * type_embeddings = nullptr;
    struct ggml_tensor * ln_e_w = nullptr, * ln_e_b = nullptr;
    struct ggml_tensor * input_tensor = nullptr;
    
    std::vector<bert_layer> layers;
    
    struct ggml_tensor * pooler_w = nullptr, * pooler_b = nullptr;
};

// ============================================================================
// C API (объявления функций)
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

struct bert_model * bert_load_model(const char * fname, int n_threads);
void bert_free_model(struct bert_model * model);

int32_t bert_n_embd(struct bert_model * model);
int32_t bert_n_layer(struct bert_model * model);

void bert_tokenize(struct bert_model * model, const std::string & text, 
                   std::vector<int64_t> & tokens, int32_t max_len);

void bert_encode(struct bert_model * model, const char * text, 
                 float * embedding, bool use_pooler);

int bert_encode_tokens(struct bert_model * model, const char * text, 
                       float * token_embeddings, int max_tokens);

#ifdef __cplusplus
}
#endif

// ============================================================================
// C++ класс BertModel (должен быть после объявления C функций)
// ============================================================================

#ifdef __cplusplus

class BertModel {
public:
    BertModel() : model_(nullptr) {}
    ~BertModel() { if (model_) bert_free_model(model_); }
    
    bool load(const std::string& model_path, int n_threads = 4) {
        model_ = bert_load_model(model_path.c_str(), n_threads);
        return model_ != nullptr;
    }
    
    std::vector<float> encodeSentence(const std::string& text, bool use_pooler = false) const {
        std::vector<float> embedding(bert_n_embd(model_));
        bert_encode(model_, text.c_str(), embedding.data(), use_pooler);
        return embedding;
    }
    
    std::pair<std::vector<int64_t>, std::vector<float>> encodeTokens(const std::string& text, int max_tokens = 64) const {
        std::vector<int64_t> tokens;
        std::vector<int64_t> token_types;
        
        bert_tokenize(model_, text, tokens, model_->hparams.n_max_tokens);
        token_types.resize(tokens.size(), 0);
        
        int N = std::min((int)tokens.size(), max_tokens);
        std::vector<float> embeddings(N * bert_n_embd(model_));
        
        int result = bert_encode_tokens(model_, text.c_str(), embeddings.data(), max_tokens);
        
        return {tokens, embeddings};
    }
    
    static float cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return 0.0f;
        
        float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
        for (size_t i = 0; i < a.size(); i++) {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        norm_a = std::sqrt(norm_a);
        norm_b = std::sqrt(norm_b);
        
        if (norm_a < 1e-8f || norm_b < 1e-8f) return 0.0f;
        return dot / (norm_a * norm_b);
    }
    
    int getEmbeddingDim() const { return bert_n_embd(model_); }
    int getNumLayers() const { return bert_n_layer(model_); }
    size_t getVocabSize() const { return model_->token_to_id.size(); }
    
    std::vector<int64_t> tokenize(const std::string& text, int max_len = 512) const {
        std::vector<int64_t> tokens;
        bert_tokenize(model_, text, tokens, max_len);
        return tokens;
    }
    
    bool isLoaded() const { return model_ != nullptr; }
    
private:
    struct bert_model * model_;
};

#endif // __cplusplus

#endif // BERT_MINIMAL_H