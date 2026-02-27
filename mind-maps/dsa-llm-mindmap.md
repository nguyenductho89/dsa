# Sơ Đồ Tư Duy: DSA trong LLM

## Cách sử dụng
1. Vẽ lại sơ đồ này trên giấy/whiteboard với MÀU SẮC khác nhau
2. Mỗi nhánh chính dùng 1 MÀU riêng
3. Thêm HÌNH VẼ nhỏ bên cạnh mỗi node
4. Ôn tập: vẽ lại từ trí nhớ, sau đó so sánh

---

## Sơ Đồ Tổng Thể

```
                                    ┌─────────────────┐
                                    │   LLM Pipeline   │
                                    └────────┬────────┘
                    ┌────────────────────────┼────────────────────────┐
                    │                        │                        │
            ┌───────▼───────┐       ┌───────▼───────┐       ┌───────▼───────┐
            │  INPUT LAYER  │       │ PROCESSING    │       │ OUTPUT LAYER  │
            │ (Tiền xử lý) │       │ (Xử lý chính) │       │ (Sinh text)   │
            └───────┬───────┘       └───────┬───────┘       └───────┬───────┘
                    │                        │                        │
        ┌───────────┼──────────┐    ┌───────┼───────┐    ┌──────────┼──────────┐
        │           │          │    │       │       │    │          │          │
   ┌────▼──┐  ┌────▼──┐  ┌───▼──┐ │  ┌────▼──┐   │  ┌─▼────┐ ┌──▼───┐ ┌───▼──┐
   │Arrays │  │Hash   │  │Trees │ │  │Graphs │   │  │Heaps │ │Sort  │ │  DP  │
   │Tensors│  │Tables │  │& BPE │ │  │Comp.  │   │  │Beam  │ │Sample│ │Viterb│
   └───┬───┘  └───┬───┘  └──┬───┘ │  └───┬───┘   │  └──┬───┘ └──┬───┘ └──┬───┘
       │          │          │     │      │       │     │        │        │
  Embedding  Vocabulary  Tokenizer │  Forward    │  Search   Top-k/p  Sequence
  Vectors    Lookup      Build     │  Pass       │  Best     Sampling Decode
                                   │             │  Output
                              ┌────▼──┐    ┌─────▼────┐
                              │Attend │    │Backprop  │
                              │-tion  │    │& Optimize│
                              └───┬───┘    └────┬─────┘
                                  │             │
                             Self-Attn     Chain Rule
                             Multi-Head    Adam/SGD
                             KV-Cache      LR Schedule
```

---

## Nhánh 1: INPUT LAYER (Màu XANH LÁ)

```
INPUT LAYER
├── Arrays & Tensors
│   ├── 1D Array → Vector (embedding 1 token)
│   ├── 2D Array → Matrix (embedding cả câu)
│   ├── 3D Tensor → Batch (nhiều câu)
│   ├── Operations: matmul, transpose, reshape
│   └── LLM: input shape = (batch, seq_len, d_model)
│
├── Hash Tables
│   ├── Hash Function: string → integer
│   ├── Collision: chaining, open addressing
│   ├── O(1) average lookup
│   └── LLM: token "hello" → ID 15339 (vocab lookup)
│
└── Trees & BPE
    ├── Trie: prefix tree cho vocabulary
    ├── BPE Algorithm:
    │   ├── Bước 1: Đếm tần suất cặp ký tự
    │   ├── Bước 2: Ghép cặp phổ biến nhất
    │   └── Bước 3: Lặp lại → vocabulary
    └── LLM: GPT dùng BPE, BERT dùng WordPiece
```

---

## Nhánh 2: PROCESSING LAYER (Màu XANH DƯƠNG)

```
PROCESSING LAYER
├── Graphs & Computational Graphs
│   ├── DAG (Directed Acyclic Graph)
│   ├── Nodes = operations (matmul, add, relu, softmax)
│   ├── Edges = data flow (tensors)
│   ├── Forward: duyệt topological order
│   └── LLM: mỗi layer = subgraph, whole model = big graph
│
├── Attention Mechanism
│   ├── Self-Attention:
│   │   ├── Q = X × W_q (tôi tìm gì?)
│   │   ├── K = X × W_k (bạn có gì?)
│   │   ├── V = X × W_v (nội dung thực)
│   │   └── Output = softmax(QK^T/√d) × V
│   ├── Multi-Head:
│   │   ├── h heads chạy song song
│   │   ├── Mỗi head nhìn khác nhau
│   │   └── Concat + Linear projection
│   └── KV-Cache: lưu K,V cũ để không tính lại
│
├── Backpropagation
│   ├── Chain Rule: ∂L/∂w = ∂L/∂y × ∂y/∂w
│   ├── Duyệt NGƯỢC computational graph
│   ├── Vanishing gradient → Residual connections
│   └── LLM: gradient qua hàng chục layers
│
└── Optimization
    ├── SGD: w -= lr × grad
    ├── Momentum: tích lũy hướng đi
    ├── Adam: adaptive learning rate
    │   ├── m = β1×m + (1-β1)×grad
    │   ├── v = β2×v + (1-β2)×grad²
    │   └── w -= lr × m/(√v + ε)
    └── LR Scheduling: warmup → cosine decay
```

---

## Nhánh 3: OUTPUT LAYER (Màu ĐỎ)

```
OUTPUT LAYER
├── Heaps & Beam Search
│   ├── Max-Heap: parent ≥ children
│   ├── Priority Queue: extract best candidate
│   ├── Beam Search:
│   │   ├── Giữ K best sequences
│   │   ├── Mỗi bước: expand → score → prune
│   │   └── Kết thúc: chọn sequence score cao nhất
│   └── LLM: beam_size=4 phổ biến trong translation
│
├── Sorting & Sampling
│   ├── Partial Sort: không cần sort toàn bộ vocab
│   ├── Top-k: giữ k tokens prob cao nhất
│   ├── Top-p: giữ tokens đến cumsum ≥ p
│   ├── Temperature: logits / T trước softmax
│   └── LLM: ChatGPT dùng top-p=0.9, T=0.7
│
└── Dynamic Programming
    ├── Memoization: cache subproblem results
    ├── Viterbi: tìm sequence tốt nhất
    │   ├── dp[t][s] = best score at time t, state s
    │   └── Traceback: đi ngược tìm best path
    └── LLM: CTC decoding, constrained generation
```

---

## Kết Nối Chéo Quan Trọng

```
Arrays ←→ Attention:  matmul là core operation
Hash   ←→ Trees:      cả hai phục vụ tokenization
Graphs ←→ Backprop:   backprop CHÍNH LÀ duyệt ngược graph
Heaps  ←→ Sorting:    heap sort, cả hai dùng trong decoding
DP     ←→ Beam:       beam search LÀ một dạng DP
```

## Bài Tập Vẽ Mind Map

1. **Tuần 1-2**: Vẽ nhánh INPUT LAYER bằng tay
2. **Tuần 3-5**: Thêm nhánh PROCESSING
3. **Tuần 6-7**: Thêm nhánh OUTPUT
4. **Tuần 8-10**: Vẽ lại TOÀN BỘ từ trí nhớ
5. **Mỗi tuần**: Thêm chi tiết mới vào mind map
