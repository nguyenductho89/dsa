# Flashcards: Arrays & Tensors

> **Cách dùng**: Đọc CÂU HỎI, suy nghĩ và viết câu trả lời ra giấy,
> sau đó MỚI cuộn xuống xem ĐÁP ÁN.

---

## Card 1: Cơ bản
**Q: Array là gì? Tại sao truy cập phần tử là O(1)?**

<details>
<summary>Xem đáp án</summary>

Array là cấu trúc dữ liệu lưu các phần tử **liên tiếp** trong bộ nhớ.
Truy cập O(1) vì: `address = base_address + index × element_size`
→ Chỉ cần 1 phép tính để biết vị trí bất kỳ.

</details>

---

## Card 2: Tensor
**Q: Tensor 0D, 1D, 2D, 3D khác nhau thế nào? Cho ví dụ?**

<details>
<summary>Xem đáp án</summary>

- **0D (scalar)**: một số đơn lẻ. VD: `5`, `3.14`
- **1D (vector)**: dãy số. VD: `[1, 2, 3]` → embedding 1 token
- **2D (matrix)**: bảng số. VD: `[[1,2],[3,4]]` → weight matrix
- **3D (tensor)**: chồng bảng. VD: shape (batch, seq, dim) → batch embeddings

</details>

---

## Card 3: LLM Connection
**Q: Trong LLM, input tensor có shape (B, S, D). B, S, D là gì?**

<details>
<summary>Xem đáp án</summary>

- **B (Batch)**: số lượng câu/sequences xử lý cùng lúc
- **S (Sequence length)**: số token trong mỗi câu
- **D (Dimension)**: kích thước embedding vector của mỗi token

VD: (32, 512, 768) = 32 câu, mỗi câu 512 tokens, mỗi token là vector 768 chiều

</details>

---

## Card 4: Operations
**Q: Matrix multiplication (matmul) hoạt động thế nào? Điều kiện shape?**

<details>
<summary>Xem đáp án</summary>

A (m×n) × B (n×p) = C (m×p)

Điều kiện: **số cột A = số hàng B** (dimension n phải khớp)

Mỗi phần tử C[i][j] = tổng của A[i][:] × B[:][j] (dot product hàng i của A với cột j của B)

Trong LLM: Q×K^T là matmul → tính attention scores

</details>

---

## Card 5: Broadcasting
**Q: Broadcasting trong numpy/pytorch là gì? Cho ví dụ trong LLM?**

<details>
<summary>Xem đáp án</summary>

Broadcasting = tự động mở rộng tensor nhỏ để khớp shape tensor lớn khi tính toán.

Quy tắc: So sánh shape từ phải sang trái, dimensions phải bằng nhau hoặc bằng 1.

VD trong LLM: attention_mask shape (B, 1, 1, S) broadcast với attention_scores shape (B, H, S, S)
→ mask tự động mở rộng cho mọi head và mọi query position

</details>

---

## Card 6: Einsum
**Q: `einsum('bsh,bhd->bsd', A, B)` làm gì?**

<details>
<summary>Xem đáp án</summary>

- `b` = batch (giữ nguyên)
- `s` = sequence (giữ nguyên)
- `h` = dimension bị mất → SUMMED over (contracted)
- `d` = dimension mới từ B

→ Đây là batched matmul: với mỗi batch, nhân ma trận (s×h) với (h×d) → (s×d)

Ứng dụng: tính attention output = attention_weights × V

</details>

---

## Card 7: Thực hành
**Q: Viết code Python tạo embedding lookup (không dùng nn.Embedding)?**

<details>
<summary>Xem đáp án</summary>

```python
import numpy as np

vocab_size = 1000
embed_dim = 128

# Bảng embedding (mỗi hàng = vector cho 1 token)
embedding_table = np.random.randn(vocab_size, embed_dim)

# Token IDs input
token_ids = [42, 15, 789, 3]

# Lookup = đơn giản là indexing!
embeddings = embedding_table[token_ids]  # shape: (4, 128)
```

Bản chất nn.Embedding chỉ là **table lookup bằng array indexing**.

</details>

---

## Card 8: So sánh
**Q: Array vs Linked List - tại sao LLM chọn array/tensor?**

<details>
<summary>Xem đáp án</summary>

| | Array | Linked List |
|---|---|---|
| Truy cập | O(1) | O(n) |
| Cache | Tốt (contiguous) | Kém (scattered) |
| GPU | Song song hóa tốt | Khó song song |
| Matmul | Hiệu quả | Không thể |

LLM cần: truy cập nhanh + GPU parallelism + matmul → **Array/Tensor thắng tuyệt đối**

</details>
