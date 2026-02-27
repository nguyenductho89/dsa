# Flashcards: Graphs & Computational Graphs

---

## Card 1: Graph Basics
**Q: Directed vs Undirected graph? DAG là gì?**

<details>
<summary>Xem đáp án</summary>

- **Undirected**: edge không có hướng, A-B = B-A
- **Directed**: edge có hướng, A→B ≠ B→A
- **DAG** (Directed Acyclic Graph): directed + không có chu trình

Computational graph trong LLM là DAG vì:
- Dữ liệu chảy MỘT CHIỀU (input → output)
- Không có vòng lặp (unrolled)

</details>

---

## Card 2: Computational Graph
**Q: Computational graph biểu diễn phép tính y = wx + b như thế nào?**

<details>
<summary>Xem đáp án</summary>

```
w ──→ [×] ──→ [+] ──→ y
x ──→ [×]      ↑
                b
```

- Leaf nodes: w, x, b (inputs/parameters)
- Internal nodes: operations (×, +)
- Edges: data flow (tensor values)

Forward: tính từ trái → phải (w×x = t, t+b = y)
Backward: tính gradient từ phải → trái (∂y/∂w, ∂y/∂b)

</details>

---

## Card 3: Topological Sort
**Q: Tại sao cần topological sort trong computational graph?**

<details>
<summary>Xem đáp án</summary>

Forward pass: cần tính theo đúng thứ tự dependency.
→ Topological sort đảm bảo: mỗi node được tính SAU tất cả inputs của nó.

VD: `y = relu(wx + b)`
Thứ tự: w×x → +b → relu → y

Nếu tính sai thứ tự (VD: relu trước khi có wx+b) → crash!

Backward pass: topological sort **NGƯỢC** → tính gradient đúng thứ tự.

</details>

---

## Card 4: BFS vs DFS
**Q: BFS và DFS trong context LLM/neural networks?**

<details>
<summary>Xem đáp án</summary>

**BFS** (Breadth-First Search):
- Duyệt theo TẦNG (layer by layer)
- Dùng Queue (FIFO)
- LLM: Forward pass qua model = gần giống BFS qua layers

**DFS** (Depth-First Search):
- Duyệt SÂU hết 1 nhánh rồi quay lại
- Dùng Stack (LIFO)
- LLM: Backpropagation = dạng reverse DFS

Complexity cả hai: O(V + E), V = nodes, E = edges

</details>

---

## Card 5: Autograd
**Q: PyTorch autograd dùng DSA nào để tính gradient tự động?**

<details>
<summary>Xem đáp án</summary>

PyTorch xây dựng **dynamic computational graph** (DAG) tại runtime:

1. Mỗi tensor có `grad_fn` → pointer đến operation tạo ra nó
2. Các `grad_fn` nối nhau thành **reversed DAG**
3. `loss.backward()` → **reverse topological sort** → tính gradient

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2  # y.grad_fn = PowBackward
z = y + 3   # z.grad_fn = AddBackward
z.backward() # duyệt ngược: Add → Pow → x
print(x.grad) # 4.0 (= 2x = 2×2)
```

DSA cốt lõi: **DAG + Reverse Topological Sort**

</details>

---

## Card 6: Transformer as Graph
**Q: Vẽ computational graph đơn giản của 1 Transformer layer?**

<details>
<summary>Xem đáp án</summary>

```
Input X
    ├──→ LayerNorm ──→ Q,K,V projection
    │                      │
    │               Multi-Head Attention
    │                      │
    ├──── + (residual) ←───┘
    │
    ├──→ LayerNorm ──→ FFN (Linear → ReLU → Linear)
    │                      │
    └──── + (residual) ←───┘
              │
           Output
```

Đặc điểm: **Residual connections** = skip edges trong graph
→ Cho phép gradient chảy "tắt" qua nhiều layers

</details>
