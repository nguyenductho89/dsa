# Mnemonics - Câu Ghi Nhớ & Liên Tưởng

## Cách sử dụng
- Đọc to mỗi câu ghi nhớ 3 lần khi học
- Khi ôn tập, thử nhớ lại câu ghi nhớ TRƯỚC, rồi mới mở xem
- Tự tạo thêm câu ghi nhớ của riêng bạn!

---

## Module 01: Arrays & Tensors

### Mnemonic: "Mảng Mang Mọi Miền"
```
M - Mảng (Array) là nền tảng
M - Mang dữ liệu liên tục trong bộ nhớ (contiguous memory)
M - Mọi phần tử truy cập O(1) bằng index
M - Miền tensor = mảng đa chiều (1D → 2D → 3D → nD)
```

### Nhớ Tensor dimensions:
```
"Sợi → Tấm → Hộp → Kho"
1D = sợi dây (vector)
2D = tấm vải (matrix)
3D = hộp quà (batch of matrices)
4D = kho hàng (batch of batches)
```

### Nhớ thứ tự shape trong LLM:
```
"Bao Số Đời" = (Batch, Sequence, Dimension)
- Batch = bao nhiêu câu
- Sequence = số token
- Dimension = đời sống embedding
```

---

## Module 02: Hash Tables & Tokenization

### Mnemonic: "HASH = Hộp Ấn Số Hóa"
```
H - Hộp (bucket) chứa dữ liệu
Ấ - Ấn khóa vào → ra vị trí (hash function)
S - Số hóa: key → integer index
H - Hiệu quả O(1) trung bình
```

### Nhớ xử lý collision:
```
"Xích Mở" = 2 phương pháp chính
Xích (Chaining) = mỗi bucket có danh sách liên kết
Mở (Open Addressing) = tìm slot trống tiếp theo
```

### Nhớ quy trình Tokenization:
```
"Cắt → Tra → Số"
Cắt: cắt câu thành tokens
Tra: tra bảng vocabulary
Số: chuyển thành token IDs
```

---

## Module 03: Trees & BPE

### Mnemonic: "CÂY BPE Ghép Đôi"
```
CÂY = Cấu trúc phân nhánh
B = Byte (bắt đầu từ byte/character level)
P = Pair (tìm cặp xuất hiện nhiều nhất)
E = Encoding (ghép cặp → token mới)
Ghép Đôi = merge operation lặp lại
```

### Nhớ thuật toán BPE:
```
Câu chuyện: "Ông BPE đếm cặp đôi"
1. Ông BPE NHÌN tất cả cặp ký tự kề nhau
2. Ông ĐẾM cặp nào nhiều nhất
3. Ông GHÉP cặp đó thành 1 token mới
4. Ông LẶP LẠI cho đến khi đủ vocab size
```

### Nhớ Trie:
```
"TRIE = TRy It Everywhere"
Mỗi nhánh = 1 ký tự
Đi từ gốc đến lá = 1 từ hoàn chỉnh
Prefix chung = chung đường đi
```

---

## Module 04: Graphs & Computational Graphs

### Mnemonic: "Đồ Thị Tính Toán = Đường Ống Nước"
```
Node = Van (phép tính: +, ×, ReLU, softmax)
Edge = Ống (dữ liệu tensor chảy qua)
Forward = Nước chảy XUÔI (tính output)
Backward = Nước chảy NGƯỢC (tính gradient)
```

### Nhớ BFS vs DFS:
```
"BFS = Bạn Fen Song song" (duyệt rộng, nhiều bạn cùng lúc)
"DFS = Đi Far Sâu" (đi sâu hết 1 nhánh rồi quay lại)
```

---

## Module 05: Heaps & Beam Search

### Mnemonic: "BEAM = Bỏ Em Ấy Mất"
```
B = Best candidates giữ lại
E = Expand mỗi candidate
A = All probabilities tính toán
M = Mất (loại bỏ) candidates kém nhất

Beam width K = giữ K ứng viên tốt nhất mỗi bước
```

### Nhớ Heap property:
```
"Bố Mẹ luôn LỚN hơn Con" (Max-Heap)
"Bố Mẹ luôn NHỎ hơn Con" (Min-Heap)
Parent index i → Children: 2i+1, 2i+2
```

---

## Module 06: Dynamic Programming

### Mnemonic: "DP = Đừng Phí (tính lại)"
```
Đ - Đừng tính lại những gì đã tính
P - Phí thời gian nếu không nhớ kết quả
→ Lưu kết quả vào bảng/cache
→ Tra bảng thay vì tính lại
```

### Nhớ 2 cách tiếp cận:
```
"Trên Xuống hay Dưới Lên?"
Top-down = Memoization = đệ quy + cache (nhớ từ trên xuống)
Bottom-up = Tabulation = vòng lặp + bảng (xây từ dưới lên)
```

---

## Module 07: Sorting & Sampling

### Mnemonic: "KPT - Không Phí Token"
```
K = top-K: chọn K tokens có xác suất cao nhất
P = top-P (nucleus): chọn tokens đến khi tổng prob ≥ p
T = Temperature: điều chỉnh "độ sáng tạo"
    T < 1: tập trung, ít sáng tạo
    T = 1: bình thường
    T > 1: phân tán, nhiều sáng tạo
```

### Nhớ công thức Temperature:
```
"Nóng thì LOÃNG, Lạnh thì ĐẶC"
Temperature cao → xác suất loãng ra (phân bố đều hơn)
Temperature thấp → xác suất đặc lại (tập trung vào top)
p_i = exp(logit_i / T) / Σexp(logit_j / T)
```

---

## Module 08: Attention Mechanism

### Mnemonic: "QKV = Quán Karaoke Vui"
```
Q = Quán (Query) - "Tôi muốn hát bài gì?"
K = Karaoke (Key) - "Danh sách bài hát có gì?"
V = Vui (Value) - "Nội dung bài hát thực sự"

Attention = Chọn bài (Q×K) rồi hát (×V)
```

### Nhớ công thức Attention:
```
"Nhân Chia Mềm Nhân"
Attention(Q,K,V) = softmax(Q × K^T / √d_k) × V
                    Nhân    Chia    Mềm(softmax)  Nhân
```

### Nhớ Multi-Head:
```
"Nhiều người NHÌN cùng 1 câu, mỗi người THẤY khác nhau"
Head 1: nhìn ngữ pháp
Head 2: nhìn ngữ nghĩa
Head 3: nhìn vị trí
...
Concat tất cả lại = hiểu toàn diện
```

---

## Module 09: Backpropagation

### Mnemonic: "CHUỖI DOMINO ngược"
```
Chain Rule = Chuỗi quy tắc
∂L/∂w = ∂L/∂y × ∂y/∂x × ∂x/∂w

"Muốn biết W ảnh hưởng Loss bao nhiêu,
 đi NGƯỢC từ Loss qua từng bước về W,
 NHÂN tất cả gradient dọc đường"
```

### Nhớ Vanishing Gradient:
```
"Nhân nhỏ NHIỀU lần = GẦN BẰNG 0"
0.5 × 0.5 × 0.5 × 0.5 = 0.0625 → gradient biến mất!
Giải pháp: Residual Connection = "đường tắt" cho gradient
```

---

## Module 10: Optimization

### Mnemonic: "SAM Chạy Xuống Đồi"
```
S = SGD: chạy xuống đồi từng bước đều
A = Adam: chạy THÔNG MINH, biết tăng/giảm tốc
M = Momentum: chạy có ĐÀ, không dừng ở hố nông

w = w - lr × gradient  (SGD cơ bản)
```

### Nhớ Adam = Adaptive Moment:
```
"Adam = Anh Đi And Moment"
m = momentum (trung bình gradient) → hướng đi
v = velocity (trung bình gradient²) → tốc độ
Adam kết hợp cả 2 → đi đúng hướng VÀ đúng tốc độ
```

---

## Tổng Hợp: Câu Siêu Ghi Nhớ

```
"Mảng HASH Cây Đồ-thị, Heap DP Sort đẹp ghê,
 Attention Backprop Tối-ưu, LLM học mãi không thôi!"

Dịch:
Arrays → Hash Tables → Trees → Graphs →
Heaps → DP → Sorting →
Attention → Backpropagation → Optimization
= Toàn bộ pipeline của LLM
```
