# Flashcards: Heaps & Beam Search

---

## Card 1: Heap Property
**Q: Max-Heap và Min-Heap khác nhau thế nào? Cho ví dụ array representation?**

<details>
<summary>Xem đáp án</summary>

**Max-Heap**: parent ≥ children (root = max)
**Min-Heap**: parent ≤ children (root = min)

Array representation (0-indexed):
- Parent of i: `(i-1) // 2`
- Left child of i: `2*i + 1`
- Right child of i: `2*i + 2`

VD Max-Heap: `[90, 80, 70, 50, 60, 30, 20]`
```
        90
       /  \
     80    70
    / \   / \
  50  60 30  20
```

</details>

---

## Card 2: Heap Operations
**Q: Complexity của insert và extract trong heap?**

<details>
<summary>Xem đáp án</summary>

| Operation | Complexity | Cách hoạt động |
|-----------|-----------|----------------|
| Insert | O(log n) | Thêm cuối → sift UP |
| Extract max/min | O(log n) | Lấy root → đưa cuối lên → sift DOWN |
| Peek (xem root) | O(1) | Chỉ đọc root |
| Build heap | O(n) | Heapify từ dưới lên |

Tại sao O(log n)? Vì heap là complete binary tree → height = log n
→ Sift up/down đi tối đa log n bước.

</details>

---

## Card 3: Beam Search
**Q: Beam Search hoạt động thế nào? Khác gì Greedy Search?**

<details>
<summary>Xem đáp án</summary>

**Greedy**: Mỗi bước chọn 1 token tốt nhất → có thể miss globally optimal

**Beam Search** (beam_size = K):
1. Bước 1: Chọn K tokens tốt nhất
2. Bước 2: Với MỖI trong K sequences, expand thêm 1 token → K×V candidates
3. Bước 3: Chọn K candidates tốt nhất (theo tích xác suất)
4. Lặp lại cho đến khi gặp EOS hoặc max_length

VD: K=2, vocab=3
```
Step 1: [A(0.6), B(0.3)]           ← giữ 2 tốt nhất
Step 2: [A→X(0.4), A→Y(0.1), B→X(0.2), B→Y(0.1)]
        → giữ [A→X(0.24), B→X(0.06)]  ← top 2
```

</details>

---

## Card 4: Heap trong Beam Search
**Q: Tại sao dùng Heap/Priority Queue cho Beam Search?**

<details>
<summary>Xem đáp án</summary>

Mỗi bước beam search cần:
1. Expand K sequences → K×V candidates
2. **Chọn K tốt nhất** từ K×V candidates

Dùng **Min-Heap** size K:
- Thêm candidate vào heap
- Nếu heap.size > K → extract min (loại candidate kém nhất)
- Cuối cùng heap chứa đúng K candidates tốt nhất

Complexity: O(K×V × log K) thay vì O(K×V × log(K×V)) nếu sort toàn bộ

</details>

---

## Card 5: Length Normalization
**Q: Tại sao Beam Search cần length normalization?**

<details>
<summary>Xem đáp án</summary>

Vấn đề: Score = tích xác suất = P(w1) × P(w2) × ... × P(wn)
→ Sequence dài hơn → score NHỎ hơn (tích nhiều số < 1)
→ Bias toward short sequences!

Giải pháp: **Length normalization**
```
normalized_score = (1/n^α) × log P(w1...wn)
```
- Dùng log probability (tránh underflow)
- Chia cho length^α (α thường = 0.6-0.7)
- Sequence dài không bị phạt quá nhiều

</details>

---

## Card 6: Implementation
**Q: Implement beam search đơn giản bằng Python?**

<details>
<summary>Xem đáp án</summary>

```python
import heapq

def beam_search(model, start_token, beam_size=3, max_len=20):
    # Mỗi beam: (neg_log_prob, sequence)
    # Dùng neg vì heapq là min-heap
    beams = [(0.0, [start_token])]
    completed = []

    for _ in range(max_len):
        candidates = []
        for score, seq in beams:
            if seq[-1] == EOS_TOKEN:
                completed.append((score, seq))
                continue
            # Get next token probabilities
            probs = model.predict(seq)  # shape: (vocab_size,)
            top_k_ids = probs.argsort()[-beam_size:]
            for token_id in top_k_ids:
                new_score = score - log(probs[token_id])
                candidates.append((new_score, seq + [token_id]))

        # Keep top beam_size candidates (smallest neg_log_prob = highest prob)
        beams = heapq.nsmallest(beam_size, candidates)

    completed.extend(beams)
    best = min(completed, key=lambda x: x[0] / len(x[1]))  # length norm
    return best[1]
```

</details>
