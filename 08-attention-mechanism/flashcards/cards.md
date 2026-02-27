# Flashcards: Attention Mechanism

---

## Card 1: Intuition
**Q: Attention mechanism giải quyết vấn đề gì? Giải thích bằng ví dụ đời thường?**

<details>
<summary>Xem đáp án</summary>

**Vấn đề**: Khi đọc câu dài, mỗi từ cần "chú ý" đến các từ khác nhau.

VD: "Con mèo ngồi trên chiếu vì **nó** thích chỗ ấm"
→ "nó" cần attend mạnh đến "con mèo" (không phải "chiếu")

**Ví dụ đời thường**: Bạn ở quán cà phê đông đúc:
- Query = "Tôi đang tìm bạn tôi" (bạn cần gì)
- Key = Đặc điểm mỗi người (áo đỏ, đeo kính, tóc dài...)
- Value = Thông tin chi tiết mỗi người
- Attention = Bạn nhìn kỹ hơn vào người giống bạn mình (Q·K cao)

</details>

---

## Card 2: Math Formula
**Q: Viết và giải thích công thức Scaled Dot-Product Attention?**

<details>
<summary>Xem đáp án</summary>

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

Từng bước:
1. `QK^T`: Tính similarity giữa mỗi query và mỗi key → (seq, seq) matrix
2. `/ √d_k`: Scale down để gradient ổn định (d_k = dimension of key)
3. `softmax`: Chuyển thành probability distribution (tổng = 1 mỗi hàng)
4. `× V`: Weighted sum của values theo attention weights

Shapes (single head):
- Q: (seq, d_k)
- K: (seq, d_k)
- V: (seq, d_v)
- Output: (seq, d_v)

</details>

---

## Card 3: Why Scale?
**Q: Tại sao cần chia cho √d_k? Chuyện gì xảy ra nếu không chia?**

<details>
<summary>Xem đáp án</summary>

Khi d_k lớn:
- QK^T có giá trị LỚN (variance ≈ d_k)
- Softmax của giá trị lớn → gần one-hot (1 phần tử ≈ 1, còn lại ≈ 0)
- Gradient của softmax tại vùng saturation ≈ 0
- → **Vanishing gradient!**

Chia √d_k:
- Variance của QK^T/√d_k ≈ 1
- Softmax hoạt động ở vùng "mềm" → gradient tốt
- Attention weights phân bố hợp lý hơn

VD: d_k = 64, √d_k = 8
Trước scale: scores ≈ [-50, 80] → softmax ≈ [0, 1]
Sau scale: scores ≈ [-6, 10] → softmax ≈ [0.0001, 0.9999]

</details>

---

## Card 4: Multi-Head
**Q: Multi-Head Attention hoạt động thế nào? Tại sao cần nhiều heads?**

<details>
<summary>Xem đáp án</summary>

```python
# Thay vì 1 attention d_model chiều:
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) × W_O

# Mỗi head:
head_i = Attention(Q × W_Q_i, K × W_K_i, V × W_V_i)
```

**Tại sao nhiều heads?**
Mỗi head học KHÁC loại relationship:
- Head 1: ngữ pháp (subject-verb)
- Head 2: coreference (đại từ → danh từ)
- Head 3: vị trí gần (từ kề nhau)
- Head 4: semantic similarity

VD GPT-3: d_model=12288, h=96 heads, d_k=128 mỗi head
→ 96 "góc nhìn" khác nhau!

</details>

---

## Card 5: KV-Cache
**Q: KV-Cache là gì? Tại sao cần trong autoregressive generation?**

<details>
<summary>Xem đáp án</summary>

**Vấn đề**: Autoregressive = sinh 1 token tại 1 thời điểm.
Mỗi token mới cần attend đến TẤT CẢ tokens trước.

Không có cache: Token thứ n → tính lại K,V cho tất cả n-1 tokens trước → O(n²)

**KV-Cache** = Memoization/DP:
- Lưu K,V đã tính cho tokens trước
- Token mới: chỉ tính Q_new, concat K_new vào K_cache, V_new vào V_cache
- Attention = softmax(Q_new × K_cache^T / √d) × V_cache

```
Step 1: K=[k1], V=[v1]
Step 2: K=[k1,k2], V=[v1,v2]  ← append, không tính lại k1,v1
Step 3: K=[k1,k2,k3], V=[v1,v2,v3]
```

Giảm: O(n²) → O(n) mỗi step. Trade-off: dùng nhiều memory.

</details>

---

## Card 6: Causal Mask
**Q: Causal (autoregressive) mask hoạt động thế nào trong decoder?**

<details>
<summary>Xem đáp án</summary>

Decoder: token thứ i KHÔNG ĐƯỢC nhìn tokens sau nó (i+1, i+2, ...)

**Causal mask**: ma trận tam giác dưới
```
Mask = [[1, 0, 0, 0],    Token 1: chỉ nhìn token 1
        [1, 1, 0, 0],    Token 2: nhìn token 1,2
        [1, 1, 1, 0],    Token 3: nhìn token 1,2,3
        [1, 1, 1, 1]]    Token 4: nhìn tất cả
```

Áp dụng: Trước softmax, set vị trí mask=0 thành -∞
→ softmax(-∞) = 0 → không attend đến tokens tương lai

```python
mask = torch.triu(torch.ones(seq, seq), diagonal=1) * (-1e9)
attention = softmax(QK^T / √d + mask) × V
```

</details>

---

## Card 7: Self vs Cross
**Q: Self-Attention vs Cross-Attention?**

<details>
<summary>Xem đáp án</summary>

**Self-Attention**: Q, K, V đều từ CÙNG input
- Dùng trong: Encoder (BERT), Decoder (GPT)
- Mỗi token attend đến các token khác trong cùng sequence

**Cross-Attention**: Q từ decoder, K,V từ encoder
- Dùng trong: Encoder-Decoder model (T5, translation)
- Decoder attend đến encoder output

```
Self:  Q=X×Wq, K=X×Wk, V=X×Wv      (X = cùng nguồn)
Cross: Q=Y×Wq, K=X×Wk, V=X×Wv      (Y = decoder, X = encoder)
```

GPT (decoder-only): chỉ có Self-Attention + Causal Mask
T5 (encoder-decoder): có cả Self + Cross Attention

</details>
