# Cung Điện Ký Ức - DSA trong LLM

## Phương Pháp Loci: Ngôi Nhà DSA-LLM

Hình dung bạn đang đi qua một **ngôi nhà 3 tầng**. Mỗi phòng chứa một module DSA.
Hãy đọc chậm, nhắm mắt và hình dung thật rõ ràng.

---

## Tầng 1: Nền Tảng Dữ Liệu (Modules 1-4)

### Phòng 1: Sảnh Vào - ARRAYS & TENSORS
```
Hình ảnh: Bạn bước vào sảnh, thấy SÀN NHÀ được lát bằng các VIÊN GẠCH
vuông vức xếp thành HÀNG và CỘT hoàn hảo.

- Sàn 1 chiều (1D) = mảng 1 chiều
- Sàn mở rộng thành lưới 2D = ma trận
- Chồng nhiều tầng gạch lên = tensor 3D

Liên kết LLM: Mỗi viên gạch có khắc một CON SỐ nhỏ = embedding value
Cả sàn nhà = embedding vector của một từ
```

### Phòng 2: Phòng Khách - HASH TABLES
```
Hình ảnh: Bước vào phòng khách, bạn thấy TỦ ĐỒ có nhiều NGĂN KÉO.
Mỗi ngăn có NHÃN DÁN bên ngoài.

- Bạn nói tên đồ vật → tủ TỰ ĐỘNG mở đúng ngăn = hash function
- Hai đồ vật cùng ngăn = collision
- Mỗi ngăn kéo chứa ĐÚNG MỘT đồ vật = O(1) lookup

Liên kết LLM: Nhãn dán = token text ("hello")
             Đồ vật trong ngăn = token ID (15339)
             Cả tủ = vocabulary/tokenizer
```

### Phòng 3: Phòng Đọc Sách - TREES & BPE
```
Hình ảnh: Vào phòng đọc sách, giữa phòng có CÂY BONSAI khổng lồ.
Mỗi NHÁNH chia thành 2 nhánh nhỏ hơn.

- Gốc cây = root node
- Mỗi lá cây có viết MỘT CHỮ CÁI = character level
- Các lá GHÉP LẠI thành từ = BPE merge

Liên kết LLM: Cây bonsai đang "LỚN LÊN" = BPE training
             Ghép 2 lá thành 1 → lá mới = merge operation
             Cây cuối cùng = trained tokenizer
```

### Phòng 4: Phòng Bếp - GRAPHS & COMPUTATIONAL GRAPHS
```
Hình ảnh: Bước vào bếp, bạn thấy HỆ THỐNG ỐNG NƯỚC phức tạp.
Nước chảy từ vòi qua nhiều ống đến các bồn rửa.

- Mỗi VAN = node (phép tính)
- Mỗi ỐNG = edge (dữ liệu chảy qua)
- Nước chảy XUÔI = forward pass
- Nước chảy NGƯỢC = backward pass (backpropagation)

Liên kết LLM: Vòi nước = input tokens
             Các van xoay = layers (attention, FFN)
             Bồn rửa cuối = output probabilities
```

---

## Tầng 2: Thuật Toán Sinh Text (Modules 5-7)

### Phòng 5: Phòng Ngủ - HEAPS & BEAM SEARCH
```
Hình ảnh: Lên tầng 2, vào phòng ngủ thấy CHỒNG GỐI xếp thành HÌNH THÁP.
Gối to nhất ở dưới, nhỏ nhất trên đỉnh.

- Tháp gối = max-heap
- Luôn lấy gối trên cùng = extract max
- Thêm gối mới → tự sắp xếp = heapify

Liên kết LLM: Mỗi gối = một candidate sequence
             Kích thước gối = probability score
             Giữ lại K gối tốt nhất = beam width
             Tìm gối thoải mái nhất = best output sequence
```

### Phòng 6: Phòng Tắm - DYNAMIC PROGRAMMING
```
Hình ảnh: Vào phòng tắm, thấy GƯƠNG SỌI lớn.
Mỗi lần bạn đứng trước gương, nó NHỚGHI LẠI hình ảnh.

- Gương nhớ mặt bạn = memoization (nhớ kết quả đã tính)
- Không cần chụp lại nếu đã có = tránh tính lại
- Nhiều gương nhỏ ghép thành gương lớn = subproblems → big problem

Liên kết LLM: Gương ghi nhớ = cache trong Viterbi algorithm
             Mỗi bước đi = mỗi time step
             Con đường tốt nhất qua các gương = optimal sequence
```

### Phòng 7: Ban Công - SORTING & SAMPLING
```
Hình ảnh: Ra ban công, thấy chậu hoa xếp thành hàng.
Bạn CHỌN hoa đẹp nhất để cắm vào bình.

- Xếp hoa theo độ đẹp = sorting by probability
- Chọn K bông đẹp nhất = top-k sampling
- Chọn hoa cho đến khi "đủ đẹp" = top-p (nucleus) sampling
- Trời nóng → chọn bừa hơn = high temperature
- Trời lạnh → chỉ chọn đẹp nhất = low temperature

Liên kết LLM: Hoa = candidate tokens
             Độ đẹp = probability
             Bình hoa cuối = generated text
```

---

## Tầng 3: Cơ Chế Học (Modules 8-10)

### Phòng 8: Phòng Làm Việc - ATTENTION MECHANISM
```
Hình ảnh: Lên tầng 3, vào phòng làm việc. Có chiếc ĐÈN BÀN XOAY được.
Khi bạn đọc sách, đèn TỰ ĐỘNG hướng vào phần QUAN TRỌNG NHẤT.

- Đèn bàn = attention head
- Nhiều đèn từ nhiều góc = multi-head attention
- Độ sáng = attention weight
- Phần sáng nhất = token quan trọng nhất

Liên kết LLM: Q = "bạn đang tìm gì?" (query)
             K = "mỗi phần sách nói về gì?" (key)
             V = "nội dung thực sự" (value)
             Ánh sáng = softmax(QK^T/√d) × V
```

### Phòng 9: Phòng Tập Gym - BACKPROPAGATION
```
Hình ảnh: Vào phòng gym, thấy DÃY DOMINO xếp dài.
Đẩy quân đầu → tất cả đổ theo CHUỖI.

- Đẩy domino = tính gradient từ output
- Mỗi quân đổ → quân tiếp theo đổ = chain rule
- Quân to đổ mạnh = gradient lớn
- Quân nhỏ đổ yếu = vanishing gradient
- Dãy domino quá dài → quân cuối không đổ = vanishing gradient problem

Liên kết LLM: Dãy domino = layers của model
             Lực đẩy = loss gradient
             Điều chỉnh khoảng cách = residual connections
```

### Phòng 10: Sân Thượng - OPTIMIZATION ALGORITHMS
```
Hình ảnh: Cuối cùng, lên SÂN THƯỢNG. Bạn thấy quả BÓNG LĂNG trên
mặt sân KHÔNG BẰNG PHẲNG (có đồi, có hố).

- Bóng lăn xuống dốc = gradient descent
- Bóng lăn nhanh dần = momentum
- Bóng tự điều chỉnh tốc độ = adaptive learning rate
- SGD = bóng lăn đều đều
- Adam = bóng THÔNG MINH, biết khi nào lăn nhanh/chậm

Liên kết LLM: Mặt sân = loss landscape
             Hố sâu nhất = optimal weights
             Bóng đến đáy hố = model converged
```

---

## Hành Trình Tổng Kết

```
🏠 Đi từ TẦNG 1 (nền tảng) lên TẦNG 3 (cơ chế học)

Sảnh (Arrays) → Phòng khách (Hash) → Phòng sách (Trees) → Bếp (Graphs)
    ↓
Phòng ngủ (Heaps) → Phòng tắm (DP) → Ban công (Sorting)
    ↓
Phòng làm việc (Attention) → Gym (Backprop) → Sân thượng (Optimization)
```

## Cách Luyện Tập

1. **Lần đầu**: Đọc chậm, nhắm mắt hình dung từng phòng 2-3 phút
2. **Lần 2**: Không nhìn tài liệu, "đi bộ" qua ngôi nhà trong đầu
3. **Lần 3**: Khi đi qua mỗi phòng, nói to tên DSA + ứng dụng LLM
4. **Lần 4**: Vẽ lại sơ đồ ngôi nhà từ trí nhớ
5. **Hàng ngày**: "Đi bộ" nhanh qua ngôi nhà 1 phút trước khi học
