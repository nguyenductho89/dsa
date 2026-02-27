"""
Module 01: Arrays & Tensor Operations
Các phép toán tensor cơ bản được sử dụng trong LLM
"""
import numpy as np


# === 1. Tạo Tensors ===

def create_embedding_table(vocab_size: int, embed_dim: int) -> np.ndarray:
    """Tạo bảng embedding ngẫu nhiên (Xavier initialization)"""
    scale = np.sqrt(2.0 / (vocab_size + embed_dim))
    return np.random.randn(vocab_size, embed_dim) * scale


def lookup_embeddings(table: np.ndarray, token_ids: list) -> np.ndarray:
    """Tra bảng embedding - core operation của nn.Embedding"""
    return table[token_ids]  # Simple array indexing = O(1) per token


# === 2. Matrix Multiplication ===

def matmul_naive(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiply bằng vòng lặp - O(n³) - để hiểu concept"""
    m, n = A.shape
    n2, p = B.shape
    assert n == n2, f"Shape mismatch: {A.shape} vs {B.shape}"

    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C


def matmul_vectorized(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiply bằng numpy - nhanh hơn rất nhiều"""
    return A @ B  # hoặc np.matmul(A, B)


# === 3. Einsum - Swiss Army Knife ===

def attention_score_einsum(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """
    Tính QK^T bằng einsum
    Q: (batch, heads, seq_q, d_k)
    K: (batch, heads, seq_k, d_k)
    Output: (batch, heads, seq_q, seq_k)
    """
    return np.einsum('bhqd,bhkd->bhqk', Q, K)


def batched_matmul_einsum(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Batched matrix multiply: (b, m, n) × (b, n, p) → (b, m, p)"""
    return np.einsum('bmn,bnp->bmp', A, B)


# === 4. Softmax ===

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax"""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)  # trừ max để tránh overflow
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# === 5. Broadcasting Demo ===

def apply_attention_mask(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Áp dụng attention mask bằng broadcasting
    scores: (batch, heads, seq, seq)
    mask: (batch, 1, 1, seq) - broadcast qua heads và query positions
    """
    return scores + (1 - mask) * (-1e9)  # mask=0 → -inf → softmax=0


# === DEMO ===

if __name__ == "__main__":
    print("=" * 50)
    print("Module 01: Arrays & Tensor Operations Demo")
    print("=" * 50)

    # 1. Embedding lookup
    print("\n--- Embedding Lookup ---")
    table = create_embedding_table(vocab_size=1000, embed_dim=64)
    token_ids = [42, 15, 789]
    embeddings = lookup_embeddings(table, token_ids)
    print(f"Vocab size: 1000, Embed dim: 64")
    print(f"Token IDs: {token_ids}")
    print(f"Embeddings shape: {embeddings.shape}")  # (3, 64)

    # 2. Matrix multiply
    print("\n--- Matrix Multiplication ---")
    A = np.random.randn(3, 4)
    B = np.random.randn(4, 5)
    C_naive = matmul_naive(A, B)
    C_fast = matmul_vectorized(A, B)
    print(f"A: {A.shape} × B: {B.shape} = C: {C_fast.shape}")
    print(f"Naive == Vectorized: {np.allclose(C_naive, C_fast)}")

    # 3. Attention scores with einsum
    print("\n--- Attention Score (Einsum) ---")
    batch, heads, seq_len, d_k = 2, 4, 8, 64
    Q = np.random.randn(batch, heads, seq_len, d_k)
    K = np.random.randn(batch, heads, seq_len, d_k)
    scores = attention_score_einsum(Q, K)
    print(f"Q: {Q.shape}, K: {K.shape}")
    print(f"Attention scores: {scores.shape}")  # (2, 4, 8, 8)

    # 4. Softmax
    print("\n--- Softmax ---")
    logits = np.array([2.0, 1.0, 0.5])
    probs = softmax(logits)
    print(f"Logits: {logits}")
    print(f"Probs: {probs}")
    print(f"Sum: {probs.sum():.4f}")  # = 1.0

    print("\n--- Done! ---")
