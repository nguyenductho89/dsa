# Flashcards: Sorting & Sampling

---

## Card 1: Sorting for LLM
**Q: Tại sao LLM cần sorting? Khi nào dùng partial sort?**

<details>
<summary>Xem đáp án</summary>

LLM output: logits vector kích thước vocab (30K-100K+)
→ Cần tìm top-k tokens có prob cao nhất

**Full sort**: O(V log V) - quá chậm khi V = 50K
**Partial sort** (quickselect): O(V) average - chỉ tìm top-k, không cần sort toàn bộ

```python
# NumPy: argpartition = partial sort
top_k_indices = np.argpartition(logits, -k)[-k:]
# Nhanh hơn nhiều so với argsort cho k << V
```

</details>

---

## Card 2: Top-k Sampling
**Q: Top-k sampling hoạt động thế nào? k ảnh hưởng gì?**

<details>
<summary>Xem đáp án</summary>

1. Tính logits → softmax → probabilities
2. Chọn k tokens có prob cao nhất
3. Set prob của tất cả tokens khác = 0
4. Re-normalize prob (chia cho tổng)
5. Random sample từ k tokens này

**k nhỏ** (5-10): output tập trung, ít sáng tạo
**k lớn** (50-100): output đa dạng, có thể "lạ"
**k = 1**: = greedy decoding
**k = V**: = random sampling (không filter)

</details>

---

## Card 3: Top-p (Nucleus) Sampling
**Q: Top-p sampling khác top-k thế nào? Tại sao thường được ưa chuộng hơn?**

<details>
<summary>Xem đáp án</summary>

**Top-p**: Chọn nhóm tokens nhỏ nhất mà tổng prob ≥ p

1. Sort tokens theo prob giảm dần
2. Cộng dồn prob từ cao → thấp
3. Dừng khi cumsum ≥ p
4. Sample từ nhóm tokens này

**Ưu điểm so với top-k**:
- **Adaptive**: Khi model tự tin (1 token prob = 0.9) → chỉ chọn ít tokens
- Khi model không chắc (prob phân bố đều) → chọn nhiều tokens
- Top-k cố định k bất kể distribution → có thể chọn quá ít hoặc quá nhiều

ChatGPT default: p = 0.9

</details>

---

## Card 4: Temperature
**Q: Temperature scaling ảnh hưởng prob distribution thế nào?**

<details>
<summary>Xem đáp án</summary>

```
p_i = exp(logit_i / T) / Σ exp(logit_j / T)
```

| T | Hiệu ứng | Kết quả |
|---|-----------|---------|
| T → 0 | Prob tập trung vào token cao nhất | = argmax (greedy) |
| T = 1 | Không thay đổi | Prob gốc |
| T > 1 | Prob phân bố đều hơn | Đa dạng, "sáng tạo" |
| T → ∞ | Uniform distribution | Random hoàn toàn |

VD: logits = [2.0, 1.0, 0.5]
- T=0.5: probs = [0.84, 0.11, 0.05] → gần như chắc chắn chọn token 1
- T=1.0: probs = [0.51, 0.27, 0.22] → token 1 có ưu thế
- T=2.0: probs = [0.39, 0.31, 0.30] → gần đều nhau

</details>

---

## Card 5: Quickselect
**Q: Quickselect tìm top-k thế nào? So sánh với full quicksort?**

<details>
<summary>Xem đáp án</summary>

**Quickselect** (thuật toán của Hoare):
1. Chọn pivot
2. Partition: nhỏ hơn pivot | pivot | lớn hơn pivot
3. Nếu pivot ở vị trí k → done
4. Nếu không → chỉ recurse VÀO 1 BÊN (khác quicksort recurse cả 2 bên)

| | Quicksort | Quickselect |
|---|---|---|
| Mục tiêu | Sort toàn bộ | Tìm phần tử thứ k |
| Average | O(n log n) | **O(n)** |
| Worst | O(n²) | O(n²) |
| Recurse | Cả 2 bên | **Chỉ 1 bên** |

Trong LLM: tìm top-k từ 50K vocab → O(50K) thay vì O(50K × log(50K))

</details>

---

## Card 6: Combined Sampling
**Q: Viết code kết hợp temperature + top-k + top-p sampling?**

<details>
<summary>Xem đáp án</summary>

```python
import numpy as np

def sample_token(logits, temperature=1.0, top_k=50, top_p=0.9):
    # 1. Temperature scaling
    logits = logits / temperature

    # 2. Softmax
    probs = np.exp(logits - np.max(logits))
    probs = probs / probs.sum()

    # 3. Top-k filtering
    if top_k > 0:
        top_k_idx = np.argpartition(probs, -top_k)[-top_k:]
        mask = np.zeros_like(probs)
        mask[top_k_idx] = 1
        probs = probs * mask

    # 4. Top-p filtering
    sorted_idx = np.argsort(probs)[::-1]
    cumsum = np.cumsum(probs[sorted_idx])
    cutoff = np.searchsorted(cumsum, top_p) + 1
    keep_idx = sorted_idx[:cutoff]
    mask = np.zeros_like(probs)
    mask[keep_idx] = 1
    probs = probs * mask

    # 5. Re-normalize and sample
    probs = probs / probs.sum()
    return np.random.choice(len(probs), p=probs)
```

Thứ tự: Temperature → Top-k → Top-p → Sample

</details>
