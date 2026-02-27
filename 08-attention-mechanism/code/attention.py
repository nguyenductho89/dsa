"""
Module 08: Attention Mechanism
Implement Self-Attention và Multi-Head Attention from scratch
"""
import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# === 1. Scaled Dot-Product Attention ===

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Attention(Q, K, V) = softmax(QK^T / √d_k) × V

    Q: (..., seq_q, d_k)
    K: (..., seq_k, d_k)
    V: (..., seq_k, d_v)
    mask: (..., seq_q, seq_k) - 0 = masked, 1 = attend
    Returns: (..., seq_q, d_v), attention_weights
    """
    d_k = Q.shape[-1]

    # Step 1: QK^T → attention scores
    scores = np.matmul(Q, K.swapaxes(-2, -1))  # (..., seq_q, seq_k)

    # Step 2: Scale by √d_k
    scores = scores / np.sqrt(d_k)

    # Step 3: Apply mask (optional)
    if mask is not None:
        scores = scores + (1 - mask) * (-1e9)

    # Step 4: Softmax → attention weights
    weights = softmax(scores, axis=-1)  # (..., seq_q, seq_k)

    # Step 5: Weighted sum of values
    output = np.matmul(weights, V)  # (..., seq_q, d_v)

    return output, weights


# === 2. Causal Mask ===

def create_causal_mask(seq_len):
    """Tạo causal mask (tam giác dưới) cho decoder"""
    mask = np.tril(np.ones((seq_len, seq_len)))
    return mask  # (seq_len, seq_len)


# === 3. Multi-Head Attention ===

class MultiHeadAttention:
    """Multi-Head Attention from scratch"""

    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Weight matrices (Xavier initialization)
        scale = np.sqrt(2.0 / (d_model + self.d_k))
        self.W_q = np.random.randn(d_model, d_model) * scale
        self.W_k = np.random.randn(d_model, d_model) * scale
        self.W_v = np.random.randn(d_model, d_model) * scale
        self.W_o = np.random.randn(d_model, d_model) * scale

    def split_heads(self, x):
        """(batch, seq, d_model) → (batch, num_heads, seq, d_k)"""
        batch, seq, _ = x.shape
        x = x.reshape(batch, seq, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)  # (batch, heads, seq, d_k)

    def merge_heads(self, x):
        """(batch, num_heads, seq, d_k) → (batch, seq, d_model)"""
        batch, _, seq, _ = x.shape
        x = x.transpose(0, 2, 1, 3)  # (batch, seq, heads, d_k)
        return x.reshape(batch, seq, self.d_model)

    def forward(self, x, mask=None):
        """
        Self-Attention: Q, K, V all come from x
        x: (batch, seq, d_model)
        Returns: (batch, seq, d_model)
        """
        # Linear projections
        Q = x @ self.W_q  # (batch, seq, d_model)
        K = x @ self.W_k
        V = x @ self.W_v

        # Split into multiple heads
        Q = self.split_heads(Q)  # (batch, heads, seq, d_k)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # Scaled dot-product attention per head
        attn_output, attn_weights = scaled_dot_product_attention(Q, K, V, mask)

        # Merge heads
        output = self.merge_heads(attn_output)  # (batch, seq, d_model)

        # Final linear projection
        output = output @ self.W_o

        return output, attn_weights


# === 4. KV-Cache (for autoregressive generation) ===

class KVCacheAttention:
    """Attention with KV-Cache for efficient generation"""

    def __init__(self, d_model, num_heads):
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.k_cache = None  # (batch, heads, cached_seq, d_k)
        self.v_cache = None

    def reset_cache(self):
        self.k_cache = None
        self.v_cache = None

    def forward_with_cache(self, x, mask=None):
        """
        x: (batch, 1, d_model) - chỉ token mới nhất
        Dùng cache cho K, V trước đó
        """
        # Compute Q, K, V cho token mới
        Q = x @ self.mha.W_q
        K_new = x @ self.mha.W_k
        V_new = x @ self.mha.W_v

        Q = self.mha.split_heads(Q)
        K_new = self.mha.split_heads(K_new)
        V_new = self.mha.split_heads(V_new)

        # Append to cache
        if self.k_cache is None:
            self.k_cache = K_new
            self.v_cache = V_new
        else:
            self.k_cache = np.concatenate([self.k_cache, K_new], axis=2)
            self.v_cache = np.concatenate([self.v_cache, V_new], axis=2)

        # Attention: Q_new attends to ALL cached K, V
        output, weights = scaled_dot_product_attention(
            Q, self.k_cache, self.v_cache, mask
        )

        output = self.mha.merge_heads(output)
        output = output @ self.mha.W_o

        return output, weights


# === DEMO ===

if __name__ == "__main__":
    np.random.seed(42)
    print("=" * 50)
    print("Module 08: Attention Mechanism Demo")
    print("=" * 50)

    batch, seq_len, d_model, num_heads = 2, 8, 64, 4

    # 1. Basic Attention
    print("\n--- Scaled Dot-Product Attention ---")
    d_k = d_model // num_heads
    Q = np.random.randn(batch, seq_len, d_k)
    K = np.random.randn(batch, seq_len, d_k)
    V = np.random.randn(batch, seq_len, d_k)

    output, weights = scaled_dot_product_attention(Q, K, V)
    print(f"  Q: {Q.shape}, K: {K.shape}, V: {V.shape}")
    print(f"  Output: {output.shape}")
    print(f"  Attention weights: {weights.shape}")
    print(f"  Weights sum per row: {weights[0].sum(axis=-1)}")  # Should be all 1s

    # 2. Causal Mask
    print("\n--- Causal Mask ---")
    mask = create_causal_mask(4)
    print(f"  Causal mask (4x4):\n{mask}")

    # 3. Multi-Head Attention
    print("\n--- Multi-Head Attention ---")
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
    x = np.random.randn(batch, seq_len, d_model)

    causal_mask = create_causal_mask(seq_len)
    output, attn_weights = mha.forward(x, mask=causal_mask)
    print(f"  Input: {x.shape}")
    print(f"  Output: {output.shape}")
    print(f"  Attention weights: {attn_weights.shape}")

    # 4. KV-Cache
    print("\n--- KV-Cache (Autoregressive) ---")
    kv_attn = KVCacheAttention(d_model=d_model, num_heads=num_heads)

    # Simulate generating 5 tokens one by one
    for step in range(5):
        token = np.random.randn(1, 1, d_model)  # 1 token at a time
        output, weights = kv_attn.forward_with_cache(token)
        cache_len = kv_attn.k_cache.shape[2]
        print(f"  Step {step}: output={output.shape}, "
              f"cache_len={cache_len}, "
              f"weights={weights.shape}")

    print("\n--- Done! ---")
