#!/usr/bin/env python3
"""
Convert rubert-tiny2 to GGUF with proper alignment.
Fixed version according to GGUF specification v3.
"""

import sys
import struct
import os
import re
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
import warnings
import time
import json
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)


class GGUFWriter:
    def __init__(self, path: str, alignment: int = 32, protocol_file: str = None):
        if alignment % 8 != 0:
            raise ValueError(f"Alignment must be multiple of 8, got {alignment}")
        
        output_dir = os.path.dirname(os.path.abspath(path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        self.path = path
        self.alignment = alignment
        self.file = open(path, 'wb')
        self.tensors = []
        self.metadata = {}
        self.protocol_file_path = protocol_file
        self.protocol_data = {
            'file': protocol_file,
            'timestamp': datetime.now().isoformat(),
            'alignment': alignment,
            'sections': {},
            'tensors': []
        }
        
    def add_metadata(self, key: str, value):
        self.metadata[key] = value
    
    def add_tensor(self, name: str, data: np.ndarray, ggml_type: int = None):
        if ggml_type is None:
            if data.dtype == np.float32:
                ggml_type = 0
            elif data.dtype == np.float16:
                ggml_type = 1
            else:
                raise ValueError(f"Unsupported dtype: {data.dtype}")
        
        self.tensors.append((name, data, ggml_type))
    
    def _write_padding(self):
        pos = self.file.tell()
        pad = (self.alignment - (pos % self.alignment)) % self.alignment
        if pad:
            self.file.write(b'\x00' * pad)
        return pad
    
    def _write_string(self, s: str):
        encoded = s.encode('utf-8')
        self.file.write(struct.pack('<Q', len(encoded)))
        self.file.write(encoded)
    
    def _write_key(self, key: str):
        try:
            key.encode('ascii')
        except UnicodeEncodeError:
            raise ValueError(f"Key must be ASCII: {key}")
        self._write_string(key)
    
    def _write_value(self, value):
        if isinstance(value, str):
            self.file.write(struct.pack('<I', 8))
            self._write_string(value)
        elif isinstance(value, bool):
            self.file.write(struct.pack('<I', 7))
            self.file.write(struct.pack('<?', value))
        elif isinstance(value, int):
            if -2**31 <= value < 2**31:
                self.file.write(struct.pack('<I', 5))
                self.file.write(struct.pack('<i', value))
            else:
                self.file.write(struct.pack('<I', 11))
                self.file.write(struct.pack('<q', value))
        elif isinstance(value, float):
            self.file.write(struct.pack('<I', 6))
            self.file.write(struct.pack('<f', value))
        elif isinstance(value, list):
            self.file.write(struct.pack('<I', 9))
            
            if len(value) > 0:
                first = value[0]
                if isinstance(first, str):
                    arr_type = 8
                elif isinstance(first, int):
                    arr_type = 5
                elif isinstance(first, float):
                    arr_type = 6
                else:
                    arr_type = 8
                
                self.file.write(struct.pack('<I', arr_type))
                self.file.write(struct.pack('<Q', len(value)))
                
                for idx, item in enumerate(value):
                    if isinstance(item, str):
                        self._write_string(item)
                    elif isinstance(item, int):
                        if -2**31 <= item < 2**31:
                            self.file.write(struct.pack('<i', item))
                        else:
                            self.file.write(struct.pack('<q', item))
                    elif isinstance(item, float):
                        self.file.write(struct.pack('<f', item))
                    else:
                        raise ValueError(f"Unsupported array element type: {type(item)}")
                    
                    if (idx + 1) % 10000 == 0:
                        print(f"      Written {idx+1}/{len(value)} items...", flush=True)
            else:
                self.file.write(struct.pack('<I', 8))
                self.file.write(struct.pack('<Q', 0))
        else:
            raise ValueError(f"Unsupported metadata type: {type(value)}")
        
        # CRITICAL: Align after each value according to spec
        self._write_padding()
    
    def _write_tensor_info(self, name: str, shape: tuple, ggml_type: int, offset: int):
        self._write_string(name)
        self.file.write(struct.pack('<I', len(shape)))
        for dim in shape:
            self.file.write(struct.pack('<Q', dim))
        self.file.write(struct.pack('<I', ggml_type))
        self.file.write(struct.pack('<Q', offset))
    
    def write(self):
        # === SECTION 1: HEADER ===
        header_start = self.file.tell()
        self.file.write(struct.pack('<I', 0x46554747))
        self.file.write(struct.pack('<I', 3))
        
        tensor_count_pos = self.file.tell()
        self.file.write(struct.pack('<Q', 0))
        metadata_count_pos = self.file.tell()
        self.file.write(struct.pack('<Q', 0))
        
        # === SECTION 2: METADATA KV PAIRS ===
        metadata_start = self.file.tell()
        
        self.file.seek(metadata_count_pos)
        self.file.write(struct.pack('<Q', len(self.metadata)))
        self.file.seek(metadata_start)
        
        for key, value in self.metadata.items():
            self._write_key(key)
            self._write_value(value)
        
        metadata_end = self.file.tell()
        pad_before_infos = self._write_padding()
        
        # === SECTION 3: TENSOR INFOS ===
        tensor_infos_start = self.file.tell()
        
        for name, data, ggml_type in self.tensors:
            self._write_tensor_info(name, data.shape, ggml_type, 0)
        
        tensor_infos_end = self.file.tell()
        pad_before_data = self._write_padding()
        tensor_data_start = self.file.tell()
        
        # === SECTION 4: TENSOR DATA ===
        offsets = []
        
        for idx, (name, data, ggml_type) in enumerate(self.tensors):
            offset = self.file.tell() - tensor_data_start
            offsets.append(offset)
            
            tensor_start = self.file.tell()
            data_bytes = data.tobytes()
            self.file.write(data_bytes)
            tensor_end = self.file.tell()
            
            self.protocol_data['tensors'].append({
                'index': idx,
                'name': name,
                'shape': list(data.shape),
                'ggml_type': ggml_type,
                'data_start': tensor_start,
                'data_offset': offset,
                'data_size': len(data_bytes),
                'data_end': tensor_end
            })
            
            flat_data = data.flatten()
            if len(flat_data) > 0:
                first_5 = flat_data[:5].tolist()
                last_5 = flat_data[-5:].tolist() if len(flat_data) >= 5 else flat_data.tolist()
                self.protocol_data['tensors'][-1]['first_5_values'] = first_5
                self.protocol_data['tensors'][-1]['last_5_values'] = last_5
            
            self._write_padding()
        
        tensor_data_end = self.file.tell()
        
        # Second pass: update tensor infos with correct offsets
        self.file.seek(tensor_infos_start)
        for idx, (name, data, ggml_type) in enumerate(self.tensors):
            self._write_tensor_info(name, data.shape, ggml_type, offsets[idx])
        
        # Update tensor count in header
        self.file.seek(tensor_count_pos)
        self.file.write(struct.pack('<Q', len(self.tensors)))
        
        # Seek to end
        self.file.seek(0, os.SEEK_END)
        final_pos = self.file.tell()
        
        print(f"  [DEBUG] Positions:")
        print(f"    tensor_data_start: {tensor_data_start}")
        print(f"    tensor_data_end:   {tensor_data_end}")
        print(f"    tensor_data_size:  {tensor_data_end - tensor_data_start}")
        print(f"    final_pos:         {final_pos}")
        
        # Store section info in protocol
        self.protocol_data['sections'] = {
            'header': {
                'start': header_start,
                'size': 24,
                'magic': 'GGUF',
                'version': 3
            },
            'metadata': {
                'start': metadata_start,
                'end': metadata_end,
                'size': metadata_end - metadata_start,
                'count': len(self.metadata),
                'keys': list(self.metadata.keys())[:10],
                'keys_total': len(self.metadata)
            },
            'tensor_infos': {
                'start': tensor_infos_start,
                'end': tensor_infos_end,
                'size': tensor_infos_end - tensor_infos_start,
                'count': len(self.tensors),
                'pad_before': pad_before_infos
            },
            'tensor_data': {
                'start': tensor_data_start,
                'end': tensor_data_end,
                'size': tensor_data_end - tensor_data_start,
                'pad_before': pad_before_data,
                'total_tensors': len(self.tensors)
            }
        }
        
        self.protocol_data['file_size'] = final_pos
        self.protocol_data['file_size_mb'] = float(final_pos) / (1024.0 * 1024.0)
        
        self.file.close()
        print(f"  Saved to {self.path}")
        
        if self.protocol_file_path:
            with open(self.protocol_file_path, 'w', encoding='utf-8') as f:
                json.dump(self.protocol_data, f, indent=2, ensure_ascii=False)
            print(f"  Protocol saved to {self.protocol_file_path}")


def convert_tensor_name(hf_name: str) -> str:
    if hf_name == 'embeddings.word_embeddings.weight':
        return 'token_embd.weight'
    elif hf_name == 'embeddings.position_embeddings.weight':
        return 'position_embd.weight'
    elif hf_name == 'embeddings.token_type_embeddings.weight':
        return 'token_type_embd.weight'
    elif hf_name == 'embeddings.LayerNorm.weight':
        return 'embd_norm.weight'
    elif hf_name == 'embeddings.LayerNorm.bias':
        return 'embd_norm.bias'
    
    layer_match = re.match(r'encoder\.layer\.(\d+)\.(.*)', hf_name)
    if layer_match:
        layer_num = layer_match.group(1)
        rest = layer_match.group(2)
        
        if 'attention.self.query' in rest:
            return f'blk.{layer_num}.attn_q.weight' if 'weight' in rest else f'blk.{layer_num}.attn_q.bias'
        elif 'attention.self.key' in rest:
            return f'blk.{layer_num}.attn_k.weight' if 'weight' in rest else f'blk.{layer_num}.attn_k.bias'
        elif 'attention.self.value' in rest:
            return f'blk.{layer_num}.attn_v.weight' if 'weight' in rest else f'blk.{layer_num}.attn_v.bias'
        elif 'attention.output.dense' in rest:
            return f'blk.{layer_num}.attn_out.weight' if 'weight' in rest else f'blk.{layer_num}.attn_out.bias'
        elif 'attention.output.LayerNorm' in rest:
            return f'blk.{layer_num}.attn_norm.weight' if 'weight' in rest else f'blk.{layer_num}.attn_norm.bias'
        elif 'intermediate.dense' in rest:
            return f'blk.{layer_num}.ffn_up.weight' if 'weight' in rest else f'blk.{layer_num}.ffn_up.bias'
        elif 'output.dense' in rest:
            return f'blk.{layer_num}.ffn_down.weight' if 'weight' in rest else f'blk.{layer_num}.ffn_down.bias'
        elif 'output.LayerNorm' in rest:
            return f'blk.{layer_num}.ffn_norm.weight' if 'weight' in rest else f'blk.{layer_num}.ffn_norm.bias'
    
    if hf_name == 'pooler.dense.weight':
        return 'pooler.weight'
    elif hf_name == 'pooler.dense.bias':
        return 'pooler.bias'
    
    if 'classifier' in hf_name:
        return hf_name.replace('classifier', 'output')
    
    return hf_name


def normalize_token(token: str) -> str:
    if token.startswith('##'):
        return token[2:]
    return token


def convert_rubert_tiny2_to_gguf(model_path: str, output_path: str, protocol_path: str = None):
    print("=" * 60)
    print("Converting ruBERT-tiny2 to GGUF format v3")
    print("=" * 60)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    
    if protocol_path is None:
        protocol_path = output_path.replace('.gguf', '_protocol.json')
    
    print(f"\n[1/6] Loading model from {model_path}...")
    model = AutoModel.from_pretrained(model_path, output_attentions=False, output_hidden_states=False)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    config = model.config
    
    print(f"\n[2/6] Model configuration:")
    print(f"  - hidden_size: {config.hidden_size}")
    print(f"  - num_hidden_layers: {config.num_hidden_layers}")
    print(f"  - num_attention_heads: {config.num_attention_heads}")
    print(f"  - intermediate_size: {config.intermediate_size}")
    print(f"  - vocab_size: {config.vocab_size}")
    print(f"  - max_position_embeddings: {config.max_position_embeddings}")
    print(f"  - type_vocab_size: {getattr(config, 'type_vocab_size', 2)}")
    print(f"  - layer_norm_eps: {config.layer_norm_eps}")
    
    print(f"\n[3/6] Loading vocabulary...")
    start_time = time.time()
    
    vocab_dict = tokenizer.get_vocab()
    vocab_sorted_pairs = sorted(vocab_dict.items(), key=lambda item: item[1])
    vocab_sorted = [normalize_token(token) for token, _ in vocab_sorted_pairs]
    
    elapsed = time.time() - start_time
    print(f"  Vocabulary loaded and sorted in {elapsed:.1f}s")
    print(f"  Vocabulary size: {len(vocab_sorted)}")
    print(f"  First 10 tokens: {vocab_sorted[:10]}")
    print(f"  Last 10 tokens: {vocab_sorted[-10:]}")
    
    print(f"\n[4/6] Creating GGUF file: {output_path}")
    writer = GGUFWriter(output_path, alignment=32, protocol_file=protocol_path)
    
    writer.add_metadata('general.architecture', 'bert')
    writer.add_metadata('general.name', 'rubert-tiny2')
    writer.add_metadata('general.alignment', 32)
    writer.add_metadata('general.quantization_version', 1)
    writer.add_metadata('general.file_type', 1)
    
    writer.add_metadata('bert.vocab_size', config.vocab_size)
    writer.add_metadata('bert.max_position_embeddings', config.max_position_embeddings)
    writer.add_metadata('bert.hidden_size', config.hidden_size)
    writer.add_metadata('bert.intermediate_size', config.intermediate_size)
    writer.add_metadata('bert.num_attention_heads', config.num_attention_heads)
    writer.add_metadata('bert.num_hidden_layers', config.num_hidden_layers)
    writer.add_metadata('bert.layer_norm_eps', config.layer_norm_eps)
    writer.add_metadata('bert.type_vocab_size', getattr(config, 'type_vocab_size', 2))
    writer.add_metadata('bert.context_length', config.max_position_embeddings)
    
    print(f"\n  Adding vocabulary to metadata ({len(vocab_sorted)} tokens)...")
    writer.add_metadata('tokenizer.ggml.tokens', vocab_sorted)
    
    print(f"  Adding scores array...")
    writer.add_metadata('tokenizer.ggml.scores', [1.0] * len(vocab_sorted))
    
    print(f"  Adding token_type array...")
    writer.add_metadata('tokenizer.ggml.token_type', [1] * len(vocab_sorted))
    
    if tokenizer.cls_token:
        writer.add_metadata('tokenizer.ggml.cls_token_id', tokenizer.vocab.get(tokenizer.cls_token, 101))
        print(f"  CLS token: '{tokenizer.cls_token}' -> {tokenizer.vocab.get(tokenizer.cls_token, 101)}")
    if tokenizer.sep_token:
        writer.add_metadata('tokenizer.ggml.sep_token_id', tokenizer.vocab.get(tokenizer.sep_token, 102))
        print(f"  SEP token: '{tokenizer.sep_token}' -> {tokenizer.vocab.get(tokenizer.sep_token, 102)}")
    if tokenizer.unk_token:
        writer.add_metadata('tokenizer.ggml.unk_token_id', tokenizer.vocab.get(tokenizer.unk_token, 100))
        print(f"  UNK token: '{tokenizer.unk_token}' -> {tokenizer.vocab.get(tokenizer.unk_token, 100)}")
    if tokenizer.pad_token:
        writer.add_metadata('tokenizer.ggml.pad_token_id', tokenizer.vocab.get(tokenizer.pad_token, 0))
        print(f"  PAD token: '{tokenizer.pad_token}' -> {tokenizer.vocab.get(tokenizer.pad_token, 0)}")
    
    writer.add_metadata('tokenizer.ggml.bos_token_id', tokenizer.vocab.get(tokenizer.cls_token, 101) if tokenizer.cls_token else 101)
    writer.add_metadata('tokenizer.ggml.eos_token_id', tokenizer.vocab.get(tokenizer.sep_token, 102) if tokenizer.sep_token else 102)
    
    print(f"\n[5/6] Processing tensors...")
    model = model.half().eval()
    tensor_count = 0
    
    for name, tensor in model.state_dict().items():
        if 'position_ids' in name:
            continue
        
        gguf_name = convert_tensor_name(name)
        data = tensor.detach().cpu().numpy()
        
        if len(data.shape) == 2 and ('weight' in name or 'dense' in name) and 'norm' not in name:
            data = np.ascontiguousarray(data.T)
        
        if 'bias' in name or 'norm' in name or 'LayerNorm' in name:
            data = data.astype(np.float32)
            ggml_type = 0
        else:
            data = data.astype(np.float16)
            ggml_type = 1
        
        writer.add_tensor(gguf_name, data, ggml_type)
        tensor_count += 1
        
        if tensor_count % 10 == 0:
            print(f"  Processed {tensor_count} tensors...", flush=True)
        elif tensor_count <= 5:
            print(f"  Tensor {tensor_count}: {name} -> {gguf_name} {data.shape} {data.dtype}")
    
    print(f"\n  Total tensors: {tensor_count}")
    
    print(f"\n[6/6] Writing GGUF file...", flush=True)
    writer.write()
    
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    
    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Output: {output_path}")
    print(f"📊 Size: {file_size:.2f} MB")
    print(f"🎯 Tensors: {tensor_count}")
    print(f"📋 Protocol: {protocol_path}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python convert_bert_to_gguf.py <model_path> [output_path] [protocol_path]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "rubert-tiny2.gguf"
    protocol_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    try:
        convert_rubert_tiny2_to_gguf(model_path, output_path, protocol_path)
    except Exception as e:
        print(f"\n❌ ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)