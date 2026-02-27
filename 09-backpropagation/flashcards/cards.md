# Flashcards: Backpropagation

---

## Card 1: Chain Rule
**Q: Chain rule là gì? Tại sao là nền tảng của backpropagation?**

<details>
<summary>Xem đáp án</summary>

**Chain Rule**: Nếu y = f(g(x)), thì dy/dx = dy/dg × dg/dx

**Nhiều bước**: z = f(g(h(x)))
→ dz/dx = dz/dg × dg/dh × dh/dx

**Backpropagation = chain rule áp dụng trên computational graph**:
- Forward: tính output từ input
- Backward: tính gradient từ output ngược về input
- Mỗi node nhận gradient từ output → nhân với local gradient → truyền ngược

VD: y = (wx + b)²
- dy/dw = 2(wx+b) × x
- Chain: dy/dy × dy/d(wx+b) × d(wx+b)/dw = 1 × 2(wx+b) × x

</details>

---

## Card 2: Computation
**Q: Tính backprop bằng tay cho y = sigmoid(w₁x₁ + w₂x₂)?**

<details>
<summary>Xem đáp án</summary>

Forward:
```
z = w₁x₁ + w₂x₂
y = σ(z) = 1/(1 + e^(-z))
```

Backward (given dL/dy):
```
dL/dz = dL/dy × dy/dz = dL/dy × σ(z)(1-σ(z))
dL/dw₁ = dL/dz × dz/dw₁ = dL/dz × x₁
dL/dw₂ = dL/dz × dz/dw₂ = dL/dz × x₂
dL/dx₁ = dL/dz × dz/dx₁ = dL/dz × w₁
dL/dx₂ = dL/dz × dz/dx₂ = dL/dz × w₂
```

Quy luật: gradient "chảy ngược", nhân với local gradient tại mỗi node.

</details>

---

## Card 3: Vanishing Gradient
**Q: Vanishing gradient xảy ra khi nào? Giải pháp trong Transformer?**

<details>
<summary>Xem đáp án</summary>

**Xảy ra khi**: Gradient nhân qua nhiều layers, mỗi lần nhân số < 1
→ 0.5^50 ≈ 10^(-15) → gradient ≈ 0 → layers đầu KHÔNG HỌC được

**Giải pháp trong Transformer**:

1. **Residual Connections**: output = layer(x) + x
   - Gradient đi "tắt" qua phép cộng: d(x+f(x))/dx = 1 + f'(x)
   - Luôn có thành phần = 1 → gradient không biến mất

2. **Layer Normalization**: ổn định scale của activations
   - Tránh giá trị quá lớn/nhỏ → gradient ổn định

3. **Careful initialization**: Xavier/He initialization
   - Variance output ≈ variance input mỗi layer

</details>

---

## Card 4: Gradient trong Attention
**Q: Gradient chảy qua Attention layer thế nào?**

<details>
<summary>Xem đáp án</summary>

```
Forward: Attn = softmax(QK^T/√d) × V

Backward (dL/dAttn given):
1. dL/dV = softmax(QK^T/√d)^T × dL/dAttn
2. dL/d(softmax_output) = dL/dAttn × V^T
3. dL/d(QK^T/√d) = jacobian_softmax × dL/d(softmax_output)
4. dL/dQ = dL/d(QK^T/√d) × K / √d
5. dL/dK = dL/d(QK^T/√d)^T × Q / √d
```

Điểm quan trọng:
- Softmax Jacobian phức tạp nhất (matrix, không phải scalar)
- Gradient chảy đến cả Q, K, V → tất cả weights đều được update
- Residual connection: gradient CŨNG chảy trực tiếp đến input (bypass attention)

</details>

---

## Card 5: Gradient Accumulation
**Q: Gradient accumulation là gì? Tại sao LLM training cần?**

<details>
<summary>Xem đáp án</summary>

**Vấn đề**: LLM cần batch size lớn (hàng nghìn) nhưng GPU memory có hạn.

**Gradient Accumulation**:
1. Chia batch lớn thành micro-batches nhỏ
2. Forward + backward mỗi micro-batch → TÍCH LŨY gradient
3. Sau N micro-batches → update weights 1 lần

```python
optimizer.zero_grad()
for i in range(accumulation_steps):
    output = model(micro_batch[i])
    loss = criterion(output, target[i])
    loss = loss / accumulation_steps  # normalize
    loss.backward()  # gradient CỘNG DỒN trong .grad
optimizer.step()  # update 1 lần
```

Hiệu quả: effective_batch_size = micro_batch × accumulation_steps
VD: micro=8, steps=64 → effective=512

</details>

---

## Card 6: Mixed Precision
**Q: FP16/BF16 mixed precision training hoạt động thế nào?**

<details>
<summary>Xem đáp án</summary>

**Ý tưởng**: Dùng FP16 cho forward/backward (nhanh) + FP32 cho weight update (chính xác).

```
1. Master weights: FP32 (copy chính xác)
2. Forward pass: cast weights → FP16, tính bằng FP16
3. Loss scaling: nhân loss × scale_factor (tránh underflow)
4. Backward: gradient FP16
5. Unscale: chia gradient cho scale_factor
6. Update: master weights (FP32) -= lr × gradient
```

Lợi ích:
- Memory: giảm ~50% (FP16 = 2 bytes vs FP32 = 4 bytes)
- Speed: tensor cores GPU tối ưu cho FP16
- BF16: 8 bit exponent (như FP32) → ít overflow hơn FP16

</details>
