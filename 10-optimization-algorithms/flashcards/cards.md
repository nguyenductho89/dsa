# Flashcards: Optimization Algorithms

---

## Card 1: SGD
**Q: Stochastic Gradient Descent (SGD) hoạt động thế nào?**

<details>
<summary>Xem đáp án</summary>

**Công thức**: `w = w - lr × gradient`

3 variants:
1. **Batch GD**: gradient trên TOÀN BỘ dataset → chậm, ổn định
2. **Stochastic GD**: gradient trên 1 sample → nhanh, noisy
3. **Mini-batch GD**: gradient trên batch nhỏ → cân bằng

```python
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    for param in model.parameters():
        param.data -= lr * param.grad
    model.zero_grad()
```

Nhược: learning rate cố định, có thể bị kẹt ở local minimum, noisy convergence

</details>

---

## Card 2: Momentum
**Q: SGD with Momentum cải thiện SGD thế nào?**

<details>
<summary>Xem đáp án</summary>

**Ý tưởng**: Thêm "quán tính" - tích lũy hướng đi trước đó

```
v = β × v + gradient        # β thường = 0.9
w = w - lr × v
```

**Ví dụ bóng lăn xuống đồi**:
- Không momentum: bóng dừng lại ở mỗi hố nhỏ
- Có momentum: bóng có đà → vượt qua hố nhỏ → tìm hố sâu hơn

**Lợi ích**:
- Tăng tốc khi gradient cùng hướng liên tục
- Giảm dao động khi gradient đổi hướng
- Vượt qua local minima nông

</details>

---

## Card 3: Adam
**Q: Adam optimizer kết hợp những gì? Viết công thức?**

<details>
<summary>Xem đáp án</summary>

**Adam = Adaptive Moment Estimation = Momentum + RMSProp**

```
# First moment (mean of gradients) = momentum
m = β₁ × m + (1-β₁) × g

# Second moment (mean of squared gradients) = adaptive lr
v = β₂ × v + (1-β₂) × g²

# Bias correction (quan trọng ở bước đầu)
m̂ = m / (1 - β₁^t)
v̂ = v / (1 - β₂^t)

# Update
w = w - lr × m̂ / (√v̂ + ε)
```

Default hyperparams: β₁=0.9, β₂=0.999, ε=1e-8

**Tại sao popular**: Adaptive per-parameter learning rate + momentum
→ Hội tụ nhanh, ít cần tune learning rate

</details>

---

## Card 4: AdamW
**Q: AdamW khác Adam thế nào? Tại sao LLM thường dùng AdamW?**

<details>
<summary>Xem đáp án</summary>

**Vấn đề Adam + L2 regularization**:
L2 thêm λw vào gradient → bị adaptive lr scale → hiệu quả regularization GIẢM

**AdamW = Adam + Decoupled Weight Decay**:
```
# Adam: L2 reg bị scale bởi adaptive lr
g = g + λ × w  # then Adam update

# AdamW: weight decay tách riêng, không bị scale
Adam_update(g)  # normal Adam (không có λw)
w = w - lr × λ × w  # weight decay riêng
```

Tại sao LLM dùng AdamW:
- Weight decay hiệu quả → generalize tốt hơn
- GPT-3, LLaMA, BERT đều dùng AdamW
- Common config: lr=3e-4, β₁=0.9, β₂=0.95, weight_decay=0.1

</details>

---

## Card 5: Learning Rate Schedule
**Q: Warmup + Cosine Decay schedule hoạt động thế nào?**

<details>
<summary>Xem đáp án</summary>

```
LR
│
│     ╱‾‾‾‾╲
│    ╱       ╲
│   ╱         ╲
│  ╱            ╲
│ ╱              ‾‾‾‾‾
│╱
└──────────────────────── Steps
 warmup    cosine decay    min_lr
```

**Warmup** (đầu training):
- LR tăng dần từ 0 → max_lr
- Tại sao: gradient đầu rất noisy, lr lớn → diverge
- Thường: 1-5% total steps

**Cosine Decay** (sau warmup):
- LR giảm theo hình cosine từ max_lr → min_lr
- `lr = min_lr + 0.5 × (max_lr - min_lr) × (1 + cos(π × t/T))`
- Smooth, không giảm đột ngột

LLaMA config: warmup=2000 steps, cosine decay, min_lr=0.1×max_lr

</details>

---

## Card 6: Gradient Clipping
**Q: Gradient clipping là gì? Tại sao cần trong LLM training?**

<details>
<summary>Xem đáp án</summary>

**Vấn đề**: Exploding gradients → weight update quá lớn → training diverge

**Gradient Clipping by Norm**:
```python
# Tính global norm
total_norm = sqrt(sum(grad.norm()**2 for grad in all_gradients))

# Nếu norm > max_norm: scale down
if total_norm > max_norm:
    scale = max_norm / total_norm
    for grad in all_gradients:
        grad *= scale
```

**Tại sao LLM cần**:
- Model sâu (hàng chục layers) → gradient có thể explode
- Long sequences → nhiều bước chain rule
- Common: max_norm = 1.0

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

</details>
