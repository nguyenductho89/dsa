"""
Module 07: Sorting & Sampling
Implement các chiến lược sampling trong LLM
"""
import numpy as np


def softmax(x):
    x_max = np.max(x)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x)


# === 1. Greedy Decoding ===

def greedy_decode(logits):
    """Chọn token có probability cao nhất"""
    return np.argmax(logits)


# === 2. Temperature Scaling ===

def temperature_scale(logits, temperature=1.0):
    """
    Điều chỉnh "độ sáng tạo" của model
    T < 1: tập trung (confident)
    T = 1: không đổi
    T > 1: phân tán (creative)
    """
    return logits / temperature


# === 3. Top-k Sampling ===

def top_k_sample(logits, k=50, temperature=1.0):
    """
    Chọn k tokens có logit cao nhất, sample từ nhóm này
    Dùng argpartition (quickselect) → O(V) thay vì O(V log V)
    """
    # Temperature
    logits = temperature_scale(logits, temperature)

    # Top-k filtering (partial sort - O(n) average)
    if k < len(logits):
        top_k_indices = np.argpartition(logits, -k)[-k:]
        mask = np.full_like(logits, -np.inf)
        mask[top_k_indices] = logits[top_k_indices]
        logits = mask

    # Sample
    probs = softmax(logits)
    return np.random.choice(len(probs), p=probs)


# === 4. Top-p (Nucleus) Sampling ===

def top_p_sample(logits, p=0.9, temperature=1.0):
    """
    Chọn nhóm tokens nhỏ nhất mà tổng probability >= p
    Adaptive: model tự tin → ít tokens, không tự tin → nhiều tokens
    """
    # Temperature
    logits = temperature_scale(logits, temperature)
    probs = softmax(logits)

    # Sort descending
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]

    # Cumulative sum, tìm cutoff
    cumsum = np.cumsum(sorted_probs)
    cutoff_index = np.searchsorted(cumsum, p) + 1

    # Mask tokens ngoài top-p
    keep_indices = sorted_indices[:cutoff_index]
    mask = np.zeros_like(probs)
    mask[keep_indices] = probs[keep_indices]

    # Re-normalize and sample
    mask = mask / mask.sum()
    return np.random.choice(len(mask), p=mask)


# === 5. Combined Sampling (như thực tế) ===

def sample_token(logits, temperature=1.0, top_k=50, top_p=0.9):
    """
    Pipeline đầy đủ: Temperature → Top-k → Top-p → Sample
    Đây là cách ChatGPT/LLaMA thực sự sample
    """
    # 1. Temperature
    logits = logits / max(temperature, 1e-8)

    # 2. Top-k
    if top_k > 0 and top_k < len(logits):
        top_k_idx = np.argpartition(logits, -top_k)[-top_k:]
        mask = np.full_like(logits, -np.inf)
        mask[top_k_idx] = logits[top_k_idx]
        logits = mask

    # 3. Softmax
    probs = softmax(logits)

    # 4. Top-p
    if top_p < 1.0:
        sorted_idx = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_idx]
        cumsum = np.cumsum(sorted_probs)
        cutoff = np.searchsorted(cumsum, top_p) + 1
        remove_idx = sorted_idx[cutoff:]
        probs[remove_idx] = 0.0

    # 5. Re-normalize and sample
    probs = probs / probs.sum()
    return np.random.choice(len(probs), p=probs)


# === 6. Quickselect (hiểu thuật toán đằng sau top-k) ===

def quickselect(arr, k):
    """
    Tìm k phần tử lớn nhất - O(n) average
    Đây là thuật toán đằng sau np.argpartition
    """
    if len(arr) <= k:
        return arr.copy()

    pivot = arr[np.random.randint(len(arr))]
    left = arr[arr > pivot]
    equal = arr[arr == pivot]
    right = arr[arr < pivot]

    if len(left) >= k:
        return quickselect(left, k)
    elif len(left) + len(equal) >= k:
        return np.concatenate([left, equal[:k - len(left)]])
    else:
        return np.concatenate([left, equal,
                               quickselect(right, k - len(left) - len(equal))])


# === DEMO ===

if __name__ == "__main__":
    np.random.seed(42)
    print("=" * 50)
    print("Module 07: Sorting & Sampling Demo")
    print("=" * 50)

    # Giả lập logits output từ LLM (vocab_size = 10 cho dễ hiểu)
    vocab = ["the", "cat", "dog", "sat", "on", "mat", "ran", "is", "a", "big"]
    logits = np.array([2.5, 1.8, 0.5, 1.2, 0.8, 0.3, -0.5, 0.1, 0.9, -1.0])

    # 1. Greedy
    print("\n--- Greedy Decoding ---")
    idx = greedy_decode(logits)
    print(f"  Selected: '{vocab[idx]}' (index={idx})")

    # 2. Temperature comparison
    print("\n--- Temperature Comparison ---")
    for T in [0.3, 1.0, 2.0]:
        probs = softmax(temperature_scale(logits, T))
        top3 = np.argsort(probs)[-3:][::-1]
        print(f"  T={T}: top 3 = {[(vocab[i], f'{probs[i]:.3f}') for i in top3]}")

    # 3. Top-k
    print("\n--- Top-k Sampling (k=3) ---")
    counts = np.zeros(len(vocab))
    for _ in range(1000):
        idx = top_k_sample(logits, k=3)
        counts[idx] += 1
    top_counts = np.argsort(counts)[-5:][::-1]
    print(f"  1000 samples distribution:")
    for i in top_counts:
        if counts[i] > 0:
            print(f"    '{vocab[i]}': {int(counts[i])} ({counts[i]/10:.1f}%)")

    # 4. Top-p
    print("\n--- Top-p Sampling (p=0.9) ---")
    counts = np.zeros(len(vocab))
    for _ in range(1000):
        idx = top_p_sample(logits, p=0.9)
        counts[idx] += 1
    top_counts = np.argsort(counts)[-5:][::-1]
    print(f"  1000 samples distribution:")
    for i in top_counts:
        if counts[i] > 0:
            print(f"    '{vocab[i]}': {int(counts[i])} ({counts[i]/10:.1f}%)")

    # 5. Combined
    print("\n--- Combined Sampling (T=0.8, k=5, p=0.9) ---")
    counts = np.zeros(len(vocab))
    for _ in range(1000):
        idx = sample_token(logits, temperature=0.8, top_k=5, top_p=0.9)
        counts[idx] += 1
    top_counts = np.argsort(counts)[-5:][::-1]
    print(f"  1000 samples distribution:")
    for i in top_counts:
        if counts[i] > 0:
            print(f"    '{vocab[i]}': {int(counts[i])} ({counts[i]/10:.1f}%)")

    print("\n--- Done! ---")
