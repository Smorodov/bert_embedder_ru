#include "bert_minimal.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <vector>
#include <chrono>
#include <map>
#include <cstdint>
#include <unordered_map>
#include <limits>
#include <climits>

#ifdef _WIN32
#include <windows.h>
#define _USE_MATH_DEFINES
#endif

// Заглушка для ggml_free_graph если функция отсутствует
#ifndef ggml_free_graph
#define ggml_free_graph(ctx, gf) ((void)0)
#endif

// ============================================================================
// GGUF Reader
// ============================================================================

struct gguf_reader {
    std::ifstream fin;
    uint32_t alignment = 32;
    
    gguf_reader(const char * fname) : fin(fname, std::ios::binary) {
        if (!fin) {
            fprintf(stderr, "Error: cannot open file %s\n", fname);
        }
    }
    bool is_open() { return fin.is_open(); }
    
    template<typename T>
    T read() {
        T val;
        fin.read(reinterpret_cast<char*>(&val), sizeof(val));
        return val;
    }
    
    uint64_t read_u64() {
        uint64_t val;
        fin.read(reinterpret_cast<char*>(&val), sizeof(val));
        return val;
    }
    
    float read_f32() {
        float val;
        fin.read(reinterpret_cast<char*>(&val), sizeof(val));
        return val;
    }
    
    std::string read_string() {
        uint64_t len = read_u64();
        if (len == 0) return std::string();
        if (len > 1024 * 1024 * 100) {
            throw std::runtime_error("Invalid string length");
        }
        std::vector<char> buffer(len);
        fin.read(buffer.data(), len);
        return std::string(buffer.data(), len);
    }
    
    void skip_padding() {
        long pos = fin.tellg();
        if (pos < 0) return;
        long pad = (alignment - (pos % alignment)) % alignment;
        if (pad > 0) {
            fin.seekg(pad, std::ios::cur);
        }
    }
    
    void seekg(std::streampos pos) { fin.seekg(pos); }
    std::streampos tellg() { return fin.tellg(); }
};

// ============================================================================
// Tensor Statistics Functions (for debugging)
// ============================================================================

struct TensorStats {
    float min_val;
    float max_val;
    float mean;
    float variance;
    float sum;
    int nan_count;
    int inf_count;
    int total_elements;
    
    void compute(const float* data, size_t n) {
        min_val = std::numeric_limits<float>::max();
        max_val = std::numeric_limits<float>::lowest();
        mean = 0.0f;
        variance = 0.0f;
        sum = 0.0f;
        nan_count = 0;
        inf_count = 0;
        total_elements = (int)n;
        
        for (size_t i = 0; i < n; i++) {
            if (std::isnan(data[i])) {
                nan_count++;
                continue;
            }
            if (std::isinf(data[i])) {
                inf_count++;
                continue;
            }
            float val = data[i];
            sum += val;
            if (val < min_val) min_val = val;
            if (val > max_val) max_val = val;
        }
        
        int valid_count = (int)n - nan_count - inf_count;
        if (valid_count > 0) {
            mean = sum / valid_count;
            
            float sum_sq = 0.0f;
            for (size_t i = 0; i < n; i++) {
                if (!std::isnan(data[i]) && !std::isinf(data[i])) {
                    float diff = data[i] - mean;
                    sum_sq += diff * diff;
                }
            }
            variance = sum_sq / valid_count;
        }
    }
    
    void print(const char* name) {
        printf("    [STATS] %s: min=%.6f, max=%.6f, mean=%.6f, var=%.6f, sum=%.6f, nan=%d, inf=%d, total=%d\n",
               name, min_val, max_val, mean, variance, sum, nan_count, inf_count, total_elements);
        fflush(stdout);
    }
};

static void print_tensor_stats(struct ggml_tensor * tensor, const char* name) {
    if (!tensor || !tensor->data) {
        printf("    [STATS] %s: NULL tensor or data\n", name);
        return;
    }
    
    size_t n_elements = ggml_nelements(tensor);
    float* data = (float*)tensor->data;
    
    TensorStats stats;
    stats.compute(data, n_elements);
    stats.print(name);
}

// ============================================================================
// UTF-8 helper functions
// ============================================================================

static void enable_utf8_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

static std::string utf8_to_lower(const std::string& s) {
    std::string result;
    result.reserve(s.size());
    
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        
        if (c >= 'A' && c <= 'Z') {
            result.push_back(static_cast<char>(c + 32));
        }
        else if (c == 0xD0 && i + 1 < s.size()) {
            unsigned char c2 = static_cast<unsigned char>(s[i+1]);
            if (c2 >= 0x90 && c2 <= 0x9F) {
                result.push_back(0xD0);
                result.push_back(static_cast<char>(c2 + 0x20));
                i++;
            }
            else if (c2 >= 0xA0 && c2 <= 0xAF) {
                result.push_back(0xD1);
                result.push_back(static_cast<char>(c2 - 0x20));
                i++;
            }
            else {
                result.push_back(s[i]);
            }
        }
        else {
            result.push_back(s[i]);
        }
    }
    return result;
}

// ============================================================================
// Helper functions for tensor data access
// ============================================================================

static void tensor_set_data(struct ggml_tensor * tensor, const void * data, size_t size) {
    memcpy(tensor->data, data, size);
}

static void tensor_get_data(struct ggml_tensor * tensor, void * data, size_t size) {
    memcpy(data, tensor->data, size);
}

// ============================================================================
// Model Loading from GGUF
// ============================================================================

struct bert_model * bert_load_model(const char * fname, int n_threads) {
    (void)n_threads;
    
    enable_utf8_console();
    
    printf("========================================\n");
    printf("Loading BERT model: %s\n", fname);
    printf("========================================\n\n");
    fflush(stdout);
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    gguf_reader reader(fname);
    if (!reader.is_open()) {
        fprintf(stderr, "Error: cannot open model file %s\n", fname);
        return nullptr;
    }
    
    // Header
    uint32_t magic = reader.read<uint32_t>();
    uint32_t version = reader.read<uint32_t>();
    uint64_t tensor_count = reader.read_u64();
    uint64_t metadata_kv_count = reader.read_u64();
    
    printf("Header:\n");
    printf("  magic: 0x%08x %s\n", magic, magic == 0x46554747 ? "(GGUF)" : "(INVALID!)");
    printf("  version: %u\n", version);
    printf("  tensor_count: %llu\n", tensor_count);
    printf("  metadata_kv_count: %llu\n", metadata_kv_count);
    fflush(stdout);
    
    if (magic != 0x46554747) {
        fprintf(stderr, "Error: Invalid magic\n");
        return nullptr;
    }
    
    // Metadata
    printf("\n--- Loading metadata ---\n");
    
    bert_hparams hp;
    std::unordered_map<std::string, int64_t> token_to_id;
    token_to_id.reserve(100000);
    
    struct TensorInfo {
        uint32_t n_dims;
        std::vector<uint64_t> dims;
        uint32_t tensor_type;
        uint64_t offset;
    };
    std::map<std::string, TensorInfo> tensor_infos;
    
    for (uint64_t i = 0; i < metadata_kv_count; i++) {
        std::string key = reader.read_string();
        uint32_t value_type = reader.read<uint32_t>();
        
        if (key == "general.alignment") {
            reader.alignment = reader.read<uint32_t>();
            printf("  alignment: %u\n", reader.alignment);
            reader.skip_padding();
        }
        else if (key == "general.architecture") {
            std::string val = reader.read_string();
            printf("  architecture: %s\n", val.c_str());
            reader.skip_padding();
        }
        else if (key == "general.name") {
            std::string val = reader.read_string();
            printf("  name: %s\n", val.c_str());
            reader.skip_padding();
        }
        else if (key == "general.file_type") {
            uint32_t val = reader.read<uint32_t>();
            printf("  file_type: %u\n", val);
            reader.skip_padding();
        }
        else if (key == "general.quantization_version") {
            uint32_t val = reader.read<uint32_t>();
            printf("  quant_version: %u\n", val);
            reader.skip_padding();
        }
        else if (key == "bert.vocab_size") {
            hp.n_vocab = reader.read<uint32_t>();
            printf("  vocab_size: %d\n", hp.n_vocab);
            reader.skip_padding();
        }
        else if (key == "bert.max_position_embeddings") {
            hp.n_max_tokens = reader.read<uint32_t>();
            printf("  max_pos: %d\n", hp.n_max_tokens);
            reader.skip_padding();
        }
        else if (key == "bert.hidden_size") {
            hp.n_embd = reader.read<uint32_t>();
            printf("  hidden_size: %d\n", hp.n_embd);
            reader.skip_padding();
        }
        else if (key == "bert.intermediate_size") {
            hp.n_intermediate = reader.read<uint32_t>();
            printf("  intermediate: %d\n", hp.n_intermediate);
            reader.skip_padding();
        }
        else if (key == "bert.num_attention_heads") {
            hp.n_head = reader.read<uint32_t>();
            printf("  heads: %d\n", hp.n_head);
            reader.skip_padding();
        }
        else if (key == "bert.num_hidden_layers") {
            hp.n_layer = reader.read<uint32_t>();
            printf("  layers: %d\n", hp.n_layer);
            reader.skip_padding();
        }
        else if (key == "bert.type_vocab_size") {
            hp.n_type_vocab = reader.read<uint32_t>();
            printf("  type_vocab: %d\n", hp.n_type_vocab);
            reader.skip_padding();
        }
        else if (key == "bert.layer_norm_eps") {
            float val = reader.read_f32();
            hp.eps = (val < 1e-5f) ? 1e-5f : val;
            printf("  eps: %f (using %f)\n", val, hp.eps);
            reader.skip_padding();
        }
        else if (key == "bert.context_length") {
            uint32_t val = reader.read<uint32_t>();
            printf("  context_len: %u\n", val);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.cls_token_id") {
            hp.cls_token_id = reader.read<uint32_t>();
            printf("  cls_id: %d\n", hp.cls_token_id);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.sep_token_id") {
            hp.sep_token_id = reader.read<uint32_t>();
            printf("  sep_id: %d\n", hp.sep_token_id);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.unk_token_id") {
            hp.unk_token_id = reader.read<uint32_t>();
            printf("  unk_id: %d\n", hp.unk_token_id);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.pad_token_id") {
            hp.pad_token_id = reader.read<uint32_t>();
            printf("  pad_id: %d\n", hp.pad_token_id);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.bos_token_id") {
            int32_t val = reader.read<uint32_t>();
            printf("  bos_id: %d\n", val);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.eos_token_id") {
            int32_t val = reader.read<uint32_t>();
            printf("  eos_id: %d\n", val);
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.tokens") {
            uint32_t array_type = reader.read<uint32_t>();
            uint64_t vocab_size = reader.read_u64();
            printf("  tokens: type=%u, size=%llu\n", array_type, vocab_size);
            
            token_to_id.reserve(vocab_size);
            
            for (uint64_t j = 0; j < vocab_size; j++) {
                std::string token = reader.read_string();
                token_to_id[token] = static_cast<int64_t>(j);
                
                if (j < 10) {
                    printf("    [%llu] '%s'\n", j, token.c_str());
                } else if ((j + 1) % 10000 == 0) {
                    printf("    loaded %llu/%llu tokens...\n", j + 1, vocab_size);
                    fflush(stdout);
                }
            }
            printf("  loaded %zu tokens\n", token_to_id.size());
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.scores") {
            uint32_t array_type = reader.read<uint32_t>();
            uint64_t len = reader.read_u64();
            printf("  scores: type=%u, len=%llu\n", array_type, len);
            for (uint64_t j = 0; j < len; j++) {
                reader.read_f32();
            }
            reader.skip_padding();
        }
        else if (key == "tokenizer.ggml.token_type") {
            uint32_t array_type = reader.read<uint32_t>();
            uint64_t len = reader.read_u64();
            printf("  token_type: type=%u, len=%llu\n", array_type, len);
            for (uint64_t j = 0; j < len; j++) {
                reader.read<uint32_t>();
            }
            reader.skip_padding();
        }
        else {
            if (value_type == 4) reader.read<uint32_t>();
            else if (value_type == 5) reader.read<uint32_t>();
            else if (value_type == 6) reader.read_f32();
            else if (value_type == 7) reader.read<uint32_t>();
            else if (value_type == 8) reader.read_string();
            else if (value_type == 9) {
                uint32_t atype = reader.read<uint32_t>();
                uint64_t alen = reader.read_u64();
                for (uint64_t j = 0; j < alen; j++) {
                    if (atype == 8) reader.read_string();
                    else if (atype == 5) reader.read<uint32_t>();
                    else if (atype == 4) reader.read<uint32_t>();
                    else if (atype == 6) reader.read_f32();
                }
            }
            reader.skip_padding();
        }
    }
    
    printf("\n=== CONFIG ===\n");
    printf("  vocab=%d, embd=%d, layers=%d, heads=%d, max_tokens=%d, eps=%f\n",
           hp.n_vocab, hp.n_embd, hp.n_layer, hp.n_head, hp.n_max_tokens, hp.eps);
    printf("  vocabulary size: %zu\n", token_to_id.size());
    fflush(stdout);
    
    // Tensor infos
    printf("\n=== TENSOR INFOS ===\n");
    
    for (uint64_t i = 0; i < tensor_count; i++) {
        std::string name = reader.read_string();
        uint32_t n_dims = reader.read<uint32_t>();
        std::vector<uint64_t> dims(n_dims);
        for (uint32_t j = 0; j < n_dims; j++) {
            dims[j] = reader.read_u64();
        }
        uint32_t tensor_type = reader.read<uint32_t>();
        uint64_t offset = reader.read_u64();
        
        tensor_infos[name] = {n_dims, dims, tensor_type, offset};
        
        if (i < 10 || i == tensor_count - 1) {
            printf("  [%llu] %s rel_offset=%llu, type=%u\n", i, name.c_str(), offset, tensor_type);
        }
        fflush(stdout);
    }
    
    reader.skip_padding();
    
    uint64_t tensor_data_base = reader.tellg();
    printf("\n  Tensor data base offset: %llu\n", tensor_data_base);
    fflush(stdout);
    
    // ========================================================================
    // CREATE GGML CONTEXT
    // ========================================================================
    printf("\n=== CREATE GGML CONTEXT ===\n");
    
    size_t total_tensor_memory = 0;
    for (auto& pair : tensor_infos) {
        size_t n_elements = 1;
        for (auto dim : pair.second.dims) {
            n_elements *= dim;
        }
        total_tensor_memory += n_elements * sizeof(float);
    }
    
    int num_tensors = 5 + hp.n_layer * 16 + 2 + 100;
    // Increased to 500 MB extra for safety
    size_t ctx_size = ggml_tensor_overhead() * num_tensors + ggml_graph_overhead() + total_tensor_memory + 500 * 1024 * 1024;
    
    printf("  Tensor data size (F32): %.2f MB\n", total_tensor_memory / 1024.0 / 1024.0);
    printf("  Context size: %.2f MB\n", ctx_size / 1024.0 / 1024.0);
    fflush(stdout);
    
    struct ggml_init_params params = { 
        .mem_size = ctx_size, 
        .mem_buffer = NULL, 
        .no_alloc = false
    };
    struct ggml_context * ctx = ggml_init(params);
    
    if (!ctx) {
        fprintf(stderr, "Error: ggml_init failed\n");
        return nullptr;
    }
    printf("  Context created successfully (no_alloc=false)\n");
    fflush(stdout);
    
    // ========================================================================
    // CREATE TENSORS
    // ========================================================================
    printf("\n=== CREATE TENSORS ===\n");
    fflush(stdout);
    
    bert_model * model = new bert_model();
    model->hparams = hp;
    model->ctx = ctx;
    model->token_to_id = std::move(token_to_id);
    
    model->tok_embeddings = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_vocab);
    ggml_set_name(model->tok_embeddings, "tok_embeddings");
    printf("  tok_embeddings: [%d,%d]\n", hp.n_embd, hp.n_vocab);
    
    model->pos_embeddings = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_max_tokens);
    ggml_set_name(model->pos_embeddings, "pos_embeddings");
    printf("  pos_embeddings: [%d,%d]\n", hp.n_embd, hp.n_max_tokens);
    
    model->type_embeddings = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_type_vocab);
    ggml_set_name(model->type_embeddings, "type_embeddings");
    printf("  type_embeddings: [%d,%d]\n", hp.n_embd, hp.n_type_vocab);
    
    model->ln_e_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
    ggml_set_name(model->ln_e_w, "ln_e_w");
    
    model->ln_e_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
    ggml_set_name(model->ln_e_b, "ln_e_b");
    
    model->layers.resize(hp.n_layer);
    for (int i = 0; i < hp.n_layer; i++) {
        auto & l = model->layers[i];
        
        char name[64];
        
        snprintf(name, sizeof(name), "layer%d.q_w", i);
        l.q_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_embd);
        ggml_set_name(l.q_w, name);
        
        snprintf(name, sizeof(name), "layer%d.q_b", i);
        l.q_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.q_b, name);
        
        snprintf(name, sizeof(name), "layer%d.k_w", i);
        l.k_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_embd);
        ggml_set_name(l.k_w, name);
        
        snprintf(name, sizeof(name), "layer%d.k_b", i);
        l.k_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.k_b, name);
        
        snprintf(name, sizeof(name), "layer%d.v_w", i);
        l.v_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_embd);
        ggml_set_name(l.v_w, name);
        
        snprintf(name, sizeof(name), "layer%d.v_b", i);
        l.v_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.v_b, name);
        
        snprintf(name, sizeof(name), "layer%d.o_w", i);
        l.o_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_embd);
        ggml_set_name(l.o_w, name);
        
        snprintf(name, sizeof(name), "layer%d.o_b", i);
        l.o_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.o_b, name);
        
        snprintf(name, sizeof(name), "layer%d.ln_att_w", i);
        l.ln_att_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.ln_att_w, name);
        
        snprintf(name, sizeof(name), "layer%d.ln_att_b", i);
        l.ln_att_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.ln_att_b, name);
        
        snprintf(name, sizeof(name), "layer%d.ff_i_w", i);
        l.ff_i_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_intermediate);
        ggml_set_name(l.ff_i_w, name);
        
        snprintf(name, sizeof(name), "layer%d.ff_i_b", i);
        l.ff_i_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_intermediate);
        ggml_set_name(l.ff_i_b, name);
        
        snprintf(name, sizeof(name), "layer%d.ff_o_w", i);
        l.ff_o_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_intermediate, hp.n_embd);
        ggml_set_name(l.ff_o_w, name);
        
        snprintf(name, sizeof(name), "layer%d.ff_o_b", i);
        l.ff_o_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.ff_o_b, name);
        
        snprintf(name, sizeof(name), "layer%d.ln_out_w", i);
        l.ln_out_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.ln_out_w, name);
        
        snprintf(name, sizeof(name), "layer%d.ln_out_b", i);
        l.ln_out_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
        ggml_set_name(l.ln_out_b, name);
    }
    
    model->pooler_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_embd);
    ggml_set_name(model->pooler_w, "pooler_w");
    
    model->pooler_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hp.n_embd);
    ggml_set_name(model->pooler_b, "pooler_b");
    
    // CREATE INPUT TENSOR FOR REUSE
    model->input_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, hp.n_max_tokens);
    ggml_set_name(model->input_tensor, "input");
    printf("  input_tensor: [%d,%d] created for reuse\n", hp.n_embd, hp.n_max_tokens);
    
    std::map<std::string, struct ggml_tensor *> tensor_map;
    
    tensor_map["token_embd.weight"] = model->tok_embeddings;
    tensor_map["position_embd.weight"] = model->pos_embeddings;
    tensor_map["token_type_embd.weight"] = model->type_embeddings;
    tensor_map["embd_norm.weight"] = model->ln_e_w;
    tensor_map["embd_norm.bias"] = model->ln_e_b;
    tensor_map["pooler.weight"] = model->pooler_w;
    tensor_map["pooler.bias"] = model->pooler_b;
    
    for (int il = 0; il < hp.n_layer; il++) {
        std::string prefix = "blk." + std::to_string(il) + ".";
        tensor_map[prefix + "attn_q.weight"] = model->layers[il].q_w;
        tensor_map[prefix + "attn_q.bias"] = model->layers[il].q_b;
        tensor_map[prefix + "attn_k.weight"] = model->layers[il].k_w;
        tensor_map[prefix + "attn_k.bias"] = model->layers[il].k_b;
        tensor_map[prefix + "attn_v.weight"] = model->layers[il].v_w;
        tensor_map[prefix + "attn_v.bias"] = model->layers[il].v_b;
        tensor_map[prefix + "attn_out.weight"] = model->layers[il].o_w;
        tensor_map[prefix + "attn_out.bias"] = model->layers[il].o_b;
        tensor_map[prefix + "attn_norm.weight"] = model->layers[il].ln_att_w;
        tensor_map[prefix + "attn_norm.bias"] = model->layers[il].ln_att_b;
        tensor_map[prefix + "ffn_up.weight"] = model->layers[il].ff_i_w;
        tensor_map[prefix + "ffn_up.bias"] = model->layers[il].ff_i_b;
        tensor_map[prefix + "ffn_down.weight"] = model->layers[il].ff_o_w;
        tensor_map[prefix + "ffn_down.bias"] = model->layers[il].ff_o_b;
        tensor_map[prefix + "ffn_norm.weight"] = model->layers[il].ln_out_w;
        tensor_map[prefix + "ffn_norm.bias"] = model->layers[il].ln_out_b;
    }
    
    // ========================================================================
    // LOAD TENSOR DATA
    // ========================================================================
    printf("\n=== LOAD TENSOR DATA ===\n");
    
    reader.fin.seekg(0, std::ios::end);
    size_t file_size = reader.fin.tellg();
    printf("  File size: %.2f MB\n", file_size / 1024.0 / 1024.0);
    
    size_t loaded = 0;
    for (auto& pair : tensor_infos) {
        auto it = tensor_map.find(pair.first);
        if (it != tensor_map.end()) {
            uint64_t abs_offset = tensor_data_base + pair.second.offset;
            reader.fin.seekg(abs_offset, std::ios::beg);
            
            size_t n_elements = ggml_nelements(it->second);
            
            if (pair.second.tensor_type == 0) {
                reader.fin.read(reinterpret_cast<char*>(it->second->data), n_elements * sizeof(float));
                printf("  [LOAD] %s (F32, %zu elements)\n", pair.first.c_str(), n_elements);
            } 
            else if (pair.second.tensor_type == 1) {
                std::vector<uint16_t> f16_data(n_elements);
                reader.fin.read(reinterpret_cast<char*>(f16_data.data()), n_elements * sizeof(uint16_t));
                
                float * dst = (float*)it->second->data;
                for (size_t j = 0; j < n_elements; j++) {
                    dst[j] = ggml_fp16_to_fp32(f16_data[j]);
                }
                
                if (pair.first == "token_embd.weight") {
                    printf("  [LOAD] %s (F16->F32, %zu elements, first=%.6f)\n", 
                           pair.first.c_str(), n_elements, dst[0]);
                } else {
                    printf("  [LOAD] %s (F16->F32, %zu elements)\n", pair.first.c_str(), n_elements);
                }
            }
            else {
                printf("  [SKIP] %s (type=%u, not supported)\n", pair.first.c_str(), pair.second.tensor_type);
                size_t tensor_size = 0;
                for (auto dim : pair.second.dims) {
                    if (tensor_size == 0) tensor_size = dim;
                    else tensor_size *= dim;
                }
                reader.fin.seekg(tensor_size, std::ios::cur);
            }
            
            loaded++;
        }
    }
    
    printf("\n=== VERIFY WEIGHTS LOADED ===\n");
    print_tensor_stats(model->tok_embeddings, "token_embeddings");
    print_tensor_stats(model->pos_embeddings, "pos_embeddings");
    print_tensor_stats(model->type_embeddings, "type_embeddings");
    fflush(stdout);
    
    printf("\n=== MODEL LOADED ===\n");
    printf("  Loaded: %zu/%llu tensors\n", loaded, tensor_count);
    printf("  Status: %s\n", loaded == tensor_count ? "SUCCESS" : "PARTIAL");
    fflush(stdout);
    
    return model;
}

void bert_free_model(struct bert_model * model) {
    if (model) {
        if (model->ctx) ggml_free(model->ctx);
        delete model;
    }
}

int32_t bert_n_embd(struct bert_model * model) { 
    return model->hparams.n_embd; 
}

int32_t bert_n_layer(struct bert_model * model) { 
    return model->hparams.n_layer; 
}

void bert_tokenize(struct bert_model * model, const std::string & text, 
                   std::vector<int64_t> & tokens, int32_t max_len) {
    
    tokens.clear();
    tokens.push_back(model->hparams.cls_token_id);
    
    std::string lower_text = utf8_to_lower(text);
    
    std::vector<std::string> words;
    std::string current_word;
    
    for (size_t i = 0; i < lower_text.size(); i++) {
        char c = lower_text[i];
        bool is_delimiter = (c == ' ' || c == '\t' || c == '\n' || c == '.' || c == ',' || 
                             c == '!' || c == '?' || c == ';' || c == ':' || c == '(' || c == ')' ||
                             c == '-' || c == '_' || c == '"' || c == '\'' || c == '[' || c == ']');
        
        if (is_delimiter) {
            if (!current_word.empty()) {
                words.push_back(current_word);
                current_word.clear();
            }
            if (c != ' ') {
                std::string punct(1, c);
                words.push_back(punct);
            }
        } else {
            current_word += c;
        }
    }
    
    if (!current_word.empty()) {
        words.push_back(current_word);
    }
    
    int token_count = 1;
    for (const auto& word : words) {
        if (token_count >= max_len - 1) break;
        
        auto it = model->token_to_id.find(word);
        if (it != model->token_to_id.end()) {
            tokens.push_back(it->second);
            token_count++;
            continue;
        }
        
        size_t start = 0;
        while (start < word.length() && token_count < max_len - 1) {
            bool sub_found = false;
            
            for (size_t end = word.length(); end > start; end--) {
                std::string sub = word.substr(start, end - start);
                std::string search_sub = (start == 0) ? sub : "##" + sub;
                
                auto it2 = model->token_to_id.find(search_sub);
                if (it2 != model->token_to_id.end()) {
                    tokens.push_back(it2->second);
                    start = end;
                    sub_found = true;
                    token_count++;
                    break;
                }
            }
            
            if (!sub_found) {
                tokens.push_back(model->hparams.unk_token_id);
                start++;
                token_count++;
            }
        }
    }
    
    tokens.push_back(model->hparams.sep_token_id);
}

// ============================================================================
// BERT Forward Pass Layer
// ============================================================================

static struct ggml_tensor * bert_forward_layer(
    struct ggml_context * ctx,
    struct ggml_tensor * input,
    struct bert_layer & layer,
    int n_head, int d_head, int N,
    float eps) {
    
    struct ggml_tensor * Q = ggml_mul_mat(ctx, layer.q_w, input);
    Q = ggml_add(ctx, Q, ggml_repeat(ctx, layer.q_b, Q));
    Q = ggml_cont(ctx, Q);
    
    struct ggml_tensor * K = ggml_mul_mat(ctx, layer.k_w, input);
    K = ggml_add(ctx, K, ggml_repeat(ctx, layer.k_b, K));
    K = ggml_cont(ctx, K);
    
    struct ggml_tensor * V = ggml_mul_mat(ctx, layer.v_w, input);
    V = ggml_add(ctx, V, ggml_repeat(ctx, layer.v_b, V));
    V = ggml_cont(ctx, V);
    
    Q = ggml_reshape_3d(ctx, Q, d_head, n_head, N);
    K = ggml_reshape_3d(ctx, K, d_head, n_head, N);
    V = ggml_reshape_3d(ctx, V, d_head, n_head, N);
    
    Q = ggml_permute(ctx, Q, 1, 2, 0, 3);
    K = ggml_permute(ctx, K, 1, 2, 0, 3);
    V = ggml_permute(ctx, V, 1, 2, 0, 3);
    
    Q = ggml_cont(ctx, Q);
    K = ggml_cont(ctx, K);
    V = ggml_cont(ctx, V);
    
    Q = ggml_reshape_2d(ctx, Q, d_head, n_head * N);
    K = ggml_reshape_2d(ctx, K, d_head, n_head * N);
    V = ggml_reshape_2d(ctx, V, d_head, n_head * N);
    
    struct ggml_tensor * scores = ggml_mul_mat(ctx, Q, K);
    scores = ggml_cont(ctx, scores);
    
    float scale = 1.0f / sqrtf(static_cast<float>(d_head));
    scores = ggml_scale(ctx, scores, scale);
    scores = ggml_soft_max(ctx, scores);
    scores = ggml_cont(ctx, scores);
    
    struct ggml_tensor * V_T = ggml_transpose(ctx, V);
    V_T = ggml_cont(ctx, V_T);
    
    struct ggml_tensor * attn = ggml_mul_mat(ctx, scores, V_T);
    attn = ggml_cont(ctx, attn);
    
    attn = ggml_reshape_3d(ctx, attn, d_head, n_head, N);
    attn = ggml_cont(ctx, attn);
    attn = ggml_permute(ctx, attn, 2, 0, 1, 3);
    attn = ggml_cont(ctx, attn);
    attn = ggml_reshape_2d(ctx, attn, n_head * d_head, N);
    attn = ggml_cont(ctx, attn);
    
    attn = ggml_mul_mat(ctx, layer.o_w, attn);
    attn = ggml_add(ctx, attn, ggml_repeat(ctx, layer.o_b, attn));
    attn = ggml_cont(ctx, attn);
    
    struct ggml_tensor * output = ggml_add(ctx, input, attn);
    output = ggml_cont(ctx, output);
    
    output = ggml_norm(ctx, output, eps);
    output = ggml_cont(ctx, output);
    output = ggml_add(ctx,
        ggml_mul(ctx, output, ggml_repeat(ctx, layer.ln_att_w, output)),
        ggml_repeat(ctx, layer.ln_att_b, output));
    output = ggml_cont(ctx, output);
    
    struct ggml_tensor * ffn = ggml_mul_mat(ctx, layer.ff_i_w, output);
    ffn = ggml_add(ctx, ffn, ggml_repeat(ctx, layer.ff_i_b, ffn));
    ffn = ggml_cont(ctx, ffn);
    ffn = ggml_gelu(ctx, ffn);
    ffn = ggml_cont(ctx, ffn);
    
    ffn = ggml_mul_mat(ctx, layer.ff_o_w, ffn);
    ffn = ggml_add(ctx, ffn, ggml_repeat(ctx, layer.ff_o_b, ffn));
    ffn = ggml_cont(ctx, ffn);
    
    output = ggml_add(ctx, output, ffn);
    output = ggml_cont(ctx, output);
    
    output = ggml_norm(ctx, output, eps);
    output = ggml_cont(ctx, output);
    output = ggml_add(ctx,
        ggml_mul(ctx, output, ggml_repeat(ctx, layer.ln_out_w, output)),
        ggml_repeat(ctx, layer.ln_out_b, output));
    output = ggml_cont(ctx, output);
    
    return output;
}

// ============================================================================
// bert_encode_tokens - REUSES input tensor
// ============================================================================

int bert_encode_tokens(struct bert_model * model, const char * text, 
                       float * token_embeddings, int max_tokens) {
    printf("  [INFO] bert_encode_tokens: START\n");
    fflush(stdout);
    
    std::vector<int64_t> tokens;
    std::vector<int64_t> token_types;
    
    bert_tokenize(model, text, tokens, model->hparams.n_max_tokens);
    token_types.resize(tokens.size(), 0);
    
    int N = std::min((int)tokens.size(), max_tokens);
    printf("  [INFO] tokenized: %d tokens\n", N);
    fflush(stdout);
    
    const auto & hp = model->hparams;
    int n_embd = hp.n_embd;
    int n_head = hp.n_head;
    int d_head = n_embd / n_head;
    float eps = hp.eps;
    
    struct ggml_context * ctx = model->ctx;
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    
    // Create input tensor with embeddings
    std::vector<float> emb_data(N * n_embd, 0.0f);
    
    float * tok_data = (float*)model->tok_embeddings->data;
    float * pos_data = (float*)model->pos_embeddings->data;
    float * type_data = (float*)model->type_embeddings->data;
    
    for (int i = 0; i < N; i++) {
        int64_t token_id = tokens[i];
        int64_t type_id = token_types[i];
        
        if (token_id >= 0 && token_id < hp.n_vocab && type_id >= 0 && type_id < hp.n_type_vocab) {
            float * tok_row = &tok_data[token_id * n_embd];
            float * pos_row = &pos_data[i * n_embd];
            float * type_row = &type_data[type_id * n_embd];
            float * dst = &emb_data[i * n_embd];
            
            for (int j = 0; j < n_embd; j++) {
                dst[j] = tok_row[j] + pos_row[j] + type_row[j];
            }
        }
    }
    
    // REUSE input tensor
    struct ggml_tensor * inpL = model->input_tensor;
    inpL = ggml_view_2d(ctx, inpL, n_embd, N, inpL->nb[1], 0);
    memcpy(inpL->data, emb_data.data(), emb_data.size() * sizeof(float));
    
    inpL = ggml_norm(ctx, inpL, eps);
    inpL = ggml_cont(ctx, inpL);
    inpL = ggml_add(ctx,
        ggml_mul(ctx, inpL, ggml_repeat(ctx, model->ln_e_w, inpL)),
        ggml_repeat(ctx, model->ln_e_b, inpL));
    inpL = ggml_cont(ctx, inpL);
    
    for (int il = 0; il < hp.n_layer; il++) {
        inpL = bert_forward_layer(ctx, inpL, model->layers[il], n_head, d_head, N, eps);
    }
    
    // Double transpose trick for proper token normalization
    struct ggml_tensor * token_rows = ggml_transpose(ctx, inpL);
    token_rows = ggml_cont(ctx, token_rows);
    struct ggml_tensor * temp = ggml_transpose(ctx, token_rows);
    temp = ggml_cont(ctx, temp);
    temp = ggml_l2_norm(ctx, temp, eps);
    temp = ggml_cont(ctx, temp);
    struct ggml_tensor * token_vecs = ggml_transpose(ctx, temp);
    token_vecs = ggml_cont(ctx, token_vecs);
    
    ggml_build_forward_expand(gf, token_vecs);
    
    printf("  [INFO] computing graph...\n");
    fflush(stdout);
    
    int n_threads = 4;
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    
    printf("  [INFO] graph computed\n");
    fflush(stdout);
    
    // Copy token embeddings
    float * data = (float*)token_vecs->data;
    for (int i = 0; i < N; i++) {
        memcpy(token_embeddings + i * n_embd, data + i * n_embd, n_embd * sizeof(float));
    }
    
    // Освобождаем граф
    ggml_free_graph(ctx, gf);
    
    printf("  [INFO] bert_encode_tokens: DONE\n");
    fflush(stdout);
    
    return N;
}

// ============================================================================
// bert_encode - IMPROVED: normalize tokens first, then sum, then normalize
// (L2 normalization is done inside the graph, no extra CPU normalization)
// ============================================================================

void bert_encode(struct bert_model * model, const char * text, float * embedding, bool use_pooler) {
    printf("  [INFO] bert_encode (sentence level): START\n");
    fflush(stdout);
    
    std::vector<int64_t> tokens;
    std::vector<int64_t> token_types;
    
    bert_tokenize(model, text, tokens, model->hparams.n_max_tokens);
    token_types.resize(tokens.size(), 0);
    
    printf("  [INFO] tokenized: %zu tokens\n", tokens.size());
    fflush(stdout);
    
    int N = static_cast<int>(tokens.size());
    const auto & hp = model->hparams;
    int n_embd = hp.n_embd;
    int n_head = hp.n_head;
    int d_head = n_embd / n_head;
    float eps = hp.eps;
    
    struct ggml_context * ctx = model->ctx;
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    
    // Create input tensor with embeddings
    std::vector<float> emb_data(N * n_embd, 0.0f);
    
    float * tok_data = (float*)model->tok_embeddings->data;
    float * pos_data = (float*)model->pos_embeddings->data;
    float * type_data = (float*)model->type_embeddings->data;
    
    for (int i = 0; i < N; i++) {
        int64_t token_id = tokens[i];
        int64_t type_id = token_types[i];
        
        if (token_id >= 0 && token_id < hp.n_vocab && type_id >= 0 && type_id < hp.n_type_vocab) {
            float * tok_row = &tok_data[token_id * n_embd];
            float * pos_row = &pos_data[i * n_embd];
            float * type_row = &type_data[type_id * n_embd];
            float * dst = &emb_data[i * n_embd];
            
            for (int j = 0; j < n_embd; j++) {
                dst[j] = tok_row[j] + pos_row[j] + type_row[j];
            }
        }
    }
    
    // REUSE input tensor
    struct ggml_tensor * inpL = model->input_tensor;
    inpL = ggml_view_2d(ctx, inpL, n_embd, N, inpL->nb[1], 0);
    memcpy(inpL->data, emb_data.data(), emb_data.size() * sizeof(float));
    
    // Layer Norm
    inpL = ggml_norm(ctx, inpL, eps);
    inpL = ggml_cont(ctx, inpL);
    inpL = ggml_add(ctx,
        ggml_mul(ctx, inpL, ggml_repeat(ctx, model->ln_e_w, inpL)),
        ggml_repeat(ctx, model->ln_e_b, inpL));
    inpL = ggml_cont(ctx, inpL);
    
    // Transformer layers
    for (int il = 0; il < hp.n_layer; il++) {
        inpL = bert_forward_layer(ctx, inpL, model->layers[il], n_head, d_head, N, eps);
    }
    
    // ================================================================
    // IMPROVED: Normalize each token first, then sum, then normalize
    // L2 normalization is done inside the graph (no CPU fallback)
    // ================================================================
    
    // Step 1: Transpose to normalize each token individually
    struct ggml_tensor * token_rows = ggml_transpose(ctx, inpL);
    token_rows = ggml_cont(ctx, token_rows);
    
    // Step 2: Transpose back and normalize columns (which are tokens)
    struct ggml_tensor * temp = ggml_transpose(ctx, token_rows);
    temp = ggml_cont(ctx, temp);
    temp = ggml_l2_norm(ctx, temp, eps);
    temp = ggml_cont(ctx, temp);
    
    // Step 3: Transpose back to [n_embd, N] with normalized tokens
    struct ggml_tensor * normalized_tokens = ggml_transpose(ctx, temp);
    normalized_tokens = ggml_cont(ctx, normalized_tokens);
    
    // Step 4: Sum all normalized tokens (sum along token dimension)
    struct ggml_tensor * sum_vector = ggml_sum_rows(ctx, normalized_tokens);
    sum_vector = ggml_cont(ctx, sum_vector);
    
    // Step 5: Transpose to column vector [n_embd, 1]
    sum_vector = ggml_transpose(ctx, sum_vector);
    sum_vector = ggml_cont(ctx, sum_vector);
    
    // Step 6: L2 normalize the resulting vector (this is the FINAL normalization)
    struct ggml_tensor * output = ggml_l2_norm(ctx, sum_vector, eps);
    output = ggml_cont(ctx, output);
    
    ggml_build_forward_expand(gf, output);
    
    printf("  [INFO] computing graph...\n");
    fflush(stdout);
    
    int n_threads = 4;
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    
    printf("  [INFO] graph computed\n");
    fflush(stdout);
    
    // Get result (already normalized by the graph)
    memcpy(embedding, output->data, n_embd * sizeof(float));
    
    // Освобождаем граф
    ggml_free_graph(ctx, gf);
    
    // Verify (no re-normalization)
    float norm = 0.0f;
    for (int i = 0; i < n_embd; i++) {
        norm += embedding[i] * embedding[i];
    }
    norm = sqrtf(norm);
    
    printf("  [INFO] Final embedding norm: %.6f (should be ~1.0)\n", norm);
    printf("  [INFO] First 5 values: %.6f %.6f %.6f %.6f %.6f\n",
           embedding[0], embedding[1], embedding[2], embedding[3], embedding[4]);
    fflush(stdout);
    
    printf("  [INFO] bert_encode: DONE\n");
    fflush(stdout);
}