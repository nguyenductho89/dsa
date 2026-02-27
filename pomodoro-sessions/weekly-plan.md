# Kế Hoạch Pomodoro Hàng Tuần

## Nguyên Tắc Pomodoro

```
1 Pomodoro = 25 phút HỌC + 5 phút NGHỈ
4 Pomodoro liên tiếp → nghỉ dài 15-20 phút
Mỗi ngày: 2-3 Pomodoro (50-75 phút thuần học)
```

---

## Cấu Trúc Mỗi Pomodoro

### Pomodoro 1: Lý Thuyết (25 phút)
```
[0-5']   Warm-up: nhớ lại module hôm qua (Active Recall)
[5-15']  Đọc lý thuyết mới, ghi chú từ khóa
[15-25'] Vẽ thêm vào Mind Map
--- 5' nghỉ: đứng dậy, uống nước ---
```

### Pomodoro 2: Code (25 phút)
```
[0-5']   Đọc code mẫu trong thư mục code/
[5-20']  Tự implement (KHÔNG nhìn code mẫu)
[20-25'] So sánh với code mẫu, sửa lỗi
--- 5' nghỉ: nhắm mắt, thở sâu ---
```

### Pomodoro 3: Ôn Tập (25 phút)
```
[0-10']  Flashcards - Active Recall (tự trả lời trước)
[10-20'] Feynman: giải thích to thành lời hoặc viết ra
[20-25'] "Đi bộ" qua Memory Palace, liên kết module hôm nay
--- Xong! Ghi nhận tiến độ ---
```

---

## Lịch Pomodoro Mẫu Tuần 1 (Arrays & Tensors)

### Thứ 2 - Array Basics
| Pomodoro | Nội dung | Loại |
|----------|----------|------|
| P1 (25') | Array là gì, memory layout, O(1) access | Lý thuyết |
| P2 (25') | Implement array operations bằng Python | Code |
| P3 (25') | Flashcards Card 1-3 + Memory Palace phòng 1 | Ôn tập |

### Thứ 3 - Tensor Operations
| Pomodoro | Nội dung | Loại |
|----------|----------|------|
| P1 (25') | Tensor 1D→4D, reshape, transpose | Lý thuyết |
| P2 (25') | NumPy tensor operations | Code |
| P3 (25') | Flashcards Card 4-5 + ÔN Array basics (Spaced Rep lần 2) | Ôn tập |

### Thứ 4 - Einsum & Broadcasting
| Pomodoro | Nội dung | Loại |
|----------|----------|------|
| P1 (25') | Einsum notation, broadcasting rules | Lý thuyết |
| P2 (25') | Implement einsum cho matmul, attention | Code |
| P3 (25') | Flashcards Card 6 + Mnemonic "Bao Số Đời" | Ôn tập |

### Thứ 5 - Matrix Multiply trong LLM
| Pomodoro | Nội dung | Loại |
|----------|----------|------|
| P1 (25') | Matmul trong embedding, attention, FFN | Lý thuyết |
| P2 (25') | Profile matmul performance | Code |
| P3 (25') | ÔN Array basics (Spaced Rep lần 3) + Flashcards all | Ôn tập |

### Thứ 6 - Practice Day
| Pomodoro | Nội dung | Loại |
|----------|----------|------|
| P1 (25') | Implement embedding lookup from scratch | Code |
| P2 (25') | Implement batched matmul from scratch | Code |
| P3 (25') | Feynman: giải thích "Tensor trong LLM" đơn giản | Feynman |

### Thứ 7 - Review Day
| Pomodoro | Nội dung | Loại |
|----------|----------|------|
| P1 (25') | TẤT CẢ Flashcards tuần 1 (Active Recall) | Ôn tập |
| P2 (25') | Vẽ lại Mind Map từ trí nhớ | Mind Map |
| P3 (25') | "Đi bộ" Memory Palace + viết Feynman note | Tổng hợp |

---

## Template Cho Tuần 2-10

Mỗi tuần theo cùng pattern:

```
T2: Concept cơ bản          (3 Pomodoro)
T3: Concept nâng cao         (3 Pomodoro)
T4: Concept chuyên sâu       (3 Pomodoro)
T5: Ứng dụng trong LLM       (3 Pomodoro)  + Spaced Repetition
T6: Practice/Implementation  (3 Pomodoro)
T7: Review tổng hợp          (3 Pomodoro)  + Spaced Repetition
```

Tổng mỗi tuần: ~18 Pomodoro = ~7.5 giờ thuần học

---

## Tracking Sheet

```
Tuần 1 - Arrays & Tensors
T2: [ ]P1 [ ]P2 [ ]P3  Ghi chú: _______________
T3: [ ]P1 [ ]P2 [ ]P3  Ghi chú: _______________
T4: [ ]P1 [ ]P2 [ ]P3  Ghi chú: _______________
T5: [ ]P1 [ ]P2 [ ]P3  Ghi chú: _______________
T6: [ ]P1 [ ]P2 [ ]P3  Ghi chú: _______________
T7: [ ]P1 [ ]P2 [ ]P3  Ghi chú: _______________
```

## Mẹo Pomodoro Hiệu Quả

1. **Tắt thông báo** điện thoại trong 25 phút
2. **Không làm gì khác** khi đang trong Pomodoro
3. **Ghi nhanh** ý tưởng/distraction ra giấy → xử lý sau khi nghỉ
4. **Đứng dậy** trong giờ nghỉ - không ngồi lướt điện thoại
5. **Nếu bị stuck** > 5 phút → đánh dấu, chuyển sang phần tiếp theo
