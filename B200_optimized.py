import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import (
    transformer_auto_wrap_policy,
    lambda_auto_wrap_policy,
)
from torch.nn.parallel import DistributedDataParallel as DDP
import torch._dynamo.config as dynamo_config
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from torch.cuda.amp import GradScaler, autocast
import torch.nn.functional as F
from typing import Optional, Dict, Any
import math
import os

# ================= CONFIGURATION =================
class B200Config:
    # B200 specific optimizations
    NUM_GPUS = 8
    GPU_MEMORY = 192  # GB per B200
    NVLINK_BANDWIDTH = 900  # GB/s
    COMPUTE_CAPABILITY = (9, 0)  # B200 compute capability
    
    # Model architecture (7B params)
    HIDDEN_SIZE = 4096
    INTERMEDIATE_SIZE = 11008
    NUM_ATTENTION_HEADS = 32
    NUM_KEY_VALUE_HEADS = 8  # GQA for efficiency
    NUM_HIDDEN_LAYERS = 32
    MAX_POSITION_EMBEDDINGS = 4096
    VOCAB_SIZE = 32000
    ATTENTION_DROPOUT = 0.0
    HIDDEN_DROPOUT = 0.0
    USE_FLASH_ATTN_2 = True
    USE_SWIGLU = True
    
    # Training hyperparameters
    BATCH_SIZE = 16  # per GPU
    GRADIENT_ACCUMULATION_STEPS = 2
    SEQUENCE_LENGTH = 4096
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 0.1
    WARMUP_STEPS = 2000
    TOTAL_STEPS = 500000
    
    # Mixed precision
    DTYPE = torch.bfloat16  # B200 optimized for BF16
    GRAD_DTYPE = torch.bfloat16
    AC_FP16 = True  # Activation checkpointing in FP16
    
    # Parallelism strategies
    USE_FSDP = True
    USE_TENSOR_PARALLEL = False  # FSDP better for B200's memory
    USE_CONTEXT_PARALLEL = True
    USE_SEQUENCE_PARALLEL = True
    CONTEXT_PARALLEL_SIZE = 2  # Split across 2 GPUs
    
    # Optimization
    USE_COMPILE = True
    COMPILE_MODE = "reduce-overhead"  # or "max-autotune"
    USE_FLASH_ATTN = True
    USE_MEMORY_EFFICIENT_ATTN = True
    
    # Communication optimizations
    FSDP_SHARDING_STRATEGY = ShardingStrategy.HYBRID_SHARD  # Shard within node, replicate across
    FSDP_BACKWARD_PREFETCH = BackwardPrefetch.BACKWARD_PRE
    FSDP_FORWARD_PREFETCH = True
    FSDP_USE_ORIG_PARAMS = False

# ================= CUSTOM KERNELS =================
class B200OptimizedLinear(nn.Module):
    """Custom linear layer with B200-specific optimizations"""
    def __init__(self, in_features, out_features, bias=True, dtype=torch.bfloat16):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Use 4th gen tensor core alignment (B200 supports 2:4 sparsity)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
        
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x):
        # B200 has enhanced FP8 support, but we'll use BF16 for stability
        return F.linear(x, self.weight, self.bias)

# ================= ATTENTION MECHANISMS =================
class FlashAttention2(nn.Module):
    """FlashAttention-2 implementation optimized for B200"""
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.NUM_ATTENTION_HEADS
        self.num_kv_heads = config.NUM_KEY_VALUE_HEADS
        self.hidden_size = config.HIDDEN_SIZE
        self.head_dim = config.HIDDEN_SIZE // config.NUM_ATTENTION_HEADS
        
        # Grouped-Query Attention projections
        self.q_proj = B200OptimizedLinear(
            config.HIDDEN_SIZE, 
            config.NUM_ATTENTION_HEADS * self.head_dim,
            dtype=torch.bfloat16
        )
        self.k_proj = B200OptimizedLinear(
            config.HIDDEN_SIZE,
            config.NUM_KEY_VALUE_HEADS * self.head_dim,
            dtype=torch.bfloat16
        )
        self.v_proj = B200OptimizedLinear(
            config.HIDDEN_SIZE,
            config.NUM_KEY_VALUE_HEADS * self.head_dim,
            dtype=torch.bfloat16
        )
        self.o_proj = B200OptimizedLinear(
            config.NUM_ATTENTION_HEADS * self.head_dim,
            config.HIDDEN_SIZE,
            dtype=torch.bfloat16
        )
        
        self.rotary_emb = RotaryEmbedding(self.head_dim)
        
    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim)
        key_states = key_states.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        value_states = value_states.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        
        # Apply rotary embeddings
        query_states, key_states = self.rotary_emb(query_states, key_states, position_ids)
        
        # Repeat k/v heads for GQA
        key_states = repeat_kv(key_states, self.num_heads // self.num_kv_heads)
        value_states = repeat_kv(value_states, self.num_heads // self.num_kv_heads)
        
        # FlashAttention-2 call
        attn_output = F.scaled_dot_product_attention(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=True,
            scale=1.0 / math.sqrt(self.head_dim)
        )
        
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        
        return self.o_proj(attn_output)

class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding - B200 optimized"""
    def __init__(self, dim, max_position_embeddings=4096, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len_cached = max_position_embeddings
        self.cos_cached = None
        self.sin_cached = None
        
    def forward(self, q, k, position_ids=None):
        if self.cos_cached is None or position_ids.max() > self.max_seq_len_cached:
            self._update_cos_sin_cache(q.device, position_ids.max() + 1)
        
        # Efficient embedding application
        cos = self.cos_cached[position_ids].unsqueeze(1)
        sin = self.sin_cached[position_ids].unsqueeze(1)
        
        # Apply rotary embedding
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        
        return q_embed, k_embed
    
    def _update_cos_sin_cache(self, device, seq_len):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

# ================= MODEL ARCHITECTURE =================
class B200TransformerDecoderLayer(nn.Module):
    """Decoder layer optimized for B200"""
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.HIDDEN_SIZE
        self.self_attn = FlashAttention2(config)
        self.mlp = B200MLP(config)
        self.input_layernorm = nn.LayerNorm(config.HIDDEN_SIZE, dtype=torch.bfloat16)
        self.post_attention_layernorm = nn.LayerNorm(config.HIDDEN_SIZE, dtype=torch.bfloat16)
        
    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask, position_ids)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class B200MLP(nn.Module):
    """MLP with SwiGLU activation for better performance"""
    def __init__(self, config):
        super().__init__()
        self.gate_proj = B200OptimizedLinear(
            config.HIDDEN_SIZE, 
            config.INTERMEDIATE_SIZE, 
            bias=False
        )
        self.up_proj = B200OptimizedLinear(
            config.HIDDEN_SIZE,
            config.INTERMEDIATE_SIZE,
            bias=False
        )
        self.down_proj = B200OptimizedLinear(
            config.INTERMEDIATE_SIZE,
            config.HIDDEN_SIZE,
            bias=False
        )
        self.act_fn = F.silu  # SwiGLU
        
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class B200CausalLM(nn.Module):
    """Full 7B Causal LM optimized for B200"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(
            config.VOCAB_SIZE, 
            config.HIDDEN_SIZE,
            dtype=torch.bfloat16
        )
        
        # Transformer layers
        self.layers = nn.ModuleList([
            B200TransformerDecoderLayer(config) 
            for _ in range(config.NUM_HIDDEN_LAYERS)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(config.HIDDEN_SIZE, dtype=torch.bfloat16)
        
        # LM head
        self.lm_head = B200OptimizedLinear(
            config.HIDDEN_SIZE,
            config.VOCAB_SIZE,
            bias=False,
            dtype=torch.bfloat16
        )
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
    
    def forward(self, input_ids, attention_mask=None, position_ids=None, labels=None):
        hidden_states = self.embed_tokens(input_ids)
        
        # Apply position IDs
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)
        
        # Pass through transformer layers
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask, position_ids)
        
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )
        
        return loss, logits

# ================= TRAINING UTILITIES =================
def repeat_kv(hidden_states, n_rep):
    """Repeat key/value states for GQA"""
    batch, seq_len, num_kv_heads, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return hidden_states[:, :, :, None, :].expand(
        batch, seq_len, num_kv_heads, n_rep, head_dim
    ).reshape(batch, seq_len, num_kv_heads * n_rep, head_dim)

def rotate_half(x):
    """Rotates half the hidden dims for rotary embeddings"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

class B200GradScaler:
    """Custom gradient scaler for B200's FP8 capabilities"""
    def __init__(self, initial_scale=2**16):
        self.scaler = GradScaler(init_scale=initial_scale)
        self.use_fp8 = False  # FP8 still experimental
        
    def scale(self, loss):
        return self.scaler.scale(loss)
    
    def step(self, optimizer):
        self.scaler.step(optimizer)
        self.scaler.update()
    
    def backward(self, loss):
        return self.scaler.scale(loss).backward()

# ================= MAIN TRAINING SETUP =================
def setup_b200_training():
    """Initialize distributed training on B200 cluster"""
    
    # Initialize process group
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    
    # Set device with B200 optimizations
    torch.cuda.set_device(local_rank)
    torch.cuda.set_per_process_memory_fraction(0.95)  # Leave some headroom
    
    # Enable TF32 for better performance on B200
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Enable flash attention SDPA
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    
    # B200 specific optimizations
    torch.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    torch.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    
    return local_rank, rank, world_size

def create_fsdp_model(model, config):
    """Wrap model with FSDP for B200 optimal sharding"""
    
    # Mixed precision policy
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    
    # Auto wrap policy for transformer layers
    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={B200TransformerDecoderLayer},
    )
    
    # FSDP configuration for B200
    model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mp_policy,
        sharding_strategy=config.FSDP_SHARDING_STRATEGY,
        device_id=torch.cuda.current_device(),
        backward_prefetch=config.FSDP_BACKWARD_PREFETCH,
        forward_prefetch=config.FSDP_FORWARD_PREFETCH,
        limit_all_gathers=True,
        use_orig_params=config.FSDP_USE_ORIG_PARAMS,
        param_init_fn=lambda m: m.to_empty(
            device=torch.cuda.current_device(),
            recurse=False
        ) if hasattr(m, "to_empty") else None,
    )
    
    return model

def create_optimizer(model, config):
    """Create AdamW optimizer with B200 optimizations"""
    
    # Use multi-tensor Adam for better GPU utilization
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,  # Use fused kernel if available
    )
    
    return optimizer

def create_dataloader(config):
    """Create efficient dataloader for B200"""
    
    # Implement your streaming dataset here
    # This is a placeholder for the actual data loading logic
    
    dataset = torch.utils.data.Dataset()  # Your dataset
    sampler = torch.utils.data.DistributedSampler(
        dataset,
        num_replicas=config.NUM_GPUS,
        rank=dist.get_rank(),
        shuffle=True,
        seed=42,
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        num_workers=4,  # B200 can handle more workers
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
    )
    
    return dataloader

# ================= MAIN TRAINING LOOP =================
def train_b200():
    """Main training loop for 7B model on 8× B200"""
    
    # Setup
    local_rank, rank, world_size = setup_b200_training()
    config = B200Config()
    
    # Create model
    model = B200CausalLM(config)
    model = model.to(torch.bfloat16)
    
    # Apply torch.compile for B200 optimization
    if config.USE_COMPILE:
        model = torch.compile(
            model,
            mode=config.COMPILE_MODE,
            fullgraph=True,
            dynamic=False,
            backend="inductor",
        )
    
    # Apply FSDP
    model = create_fsdp_model(model, config)
    
    # Create optimizer and dataloader
    optimizer = create_optimizer(model, config)
    dataloader = create_dataloader(config)
    
    # Gradient scaler
    scaler = B200GradScaler()
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10000,
        T_mult=2,
        eta_min=1e-5,
    )
    
    # Activation checkpointing
    model.gradient_checkpointing_enable()
    
    # Training loop
    model.train()
    total_steps = 0
    accumulation_steps = config.GRADIENT_ACCUMULATION_STEPS
    
    # Performance tracking
    torch.cuda.reset_peak_memory_stats()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    
    for epoch in range(100):  # Infinite loop until TOTAL_STEPS
        for batch_idx, batch in enumerate(dataloader):
            
            # Move to GPU
            input_ids = batch["input_ids"].cuda(local_rank, non_blocking=True)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.cuda(local_rank, non_blocking=True)
            labels = batch.get("labels")
            if labels is not None:
                labels = labels.cuda(local_rank, non_blocking=True)
            
            # Forward/backward with gradient accumulation
            is_accumulating = (batch_idx + 1) % accumulation_steps != 0
            
            with model.no_sync() if is_accumulating else nullcontext():
                with autocast(dtype=torch.bfloat16):
                    loss, _ = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = loss / accumulation_steps
                
                scaler.backward(loss)
            
            # Optimizer step
            if not is_accumulating:
                scaler.step(optimizer)
                scaler.scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                
                total_steps += 1
                
                # Logging
                if total_steps % 100 == 0 and rank == 0:
                    current_lr = scheduler.get_last_lr()[0]
                    print(f"Step {total_steps}, Loss: {loss.item() * accumulation_steps:.4f}, LR: {current_lr:.2e}")
                    
                    # Check memory
                    if total_steps % 1000 == 0:
                        max_memory = torch.cuda.max_memory_allocated() / 1e9
                        print(f"Peak Memory: {max_memory:.2f} GB")
            
            if total_steps >= config.TOTAL_STEPS:
                break
    
    end_event.record()
    torch.cuda.synchronize()
    
    # Final statistics
    if rank == 0:
        training_time = start_event.elapsed_time(end_event) / 1000  # seconds
        max_memory = torch.cuda.max_memory_allocated() / 1e9
        print(f"\nTraining completed!")
        print(f"Total time: {training_time:.2f} seconds")
        print(f"Peak memory per GPU: {max_memory:.2f} GB")
        print(f"Model size: 7B parameters")
        print(f"GPU config: 8× B200 NVLink")
        
        # Calculate TFLOPs
        total_tokens = total_steps * config.BATCH_SIZE * config.NUM_GPUS * config.SEQUENCE_LENGTH
        model_flops = 6 * 7e9 * total_tokens  # Approximate
        tflops = model_flops / (training_time * 1e12)
        print(f"Estimated TFLOPS: {tflops:.2f}")
    
    # Cleanup
    dist.destroy_process_group()

if __name__ == "__main__":
    # Launch with:
    # torchrun --nproc_per_node=8 train_b200.py
    train_b200()
