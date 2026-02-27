# Feynman Technique - Template Ghi Chú

## Cách Sử Dụng

```
Bước 1: Viết TÊN chủ đề lên đầu
Bước 2: GIẢI THÍCH bằng ngôn ngữ đơn giản (như dạy trẻ 12 tuổi)
Bước 3: Phát hiện LỖ HỔNG - chỗ nào không giải thích được?
Bước 4: QUAY LẠI tài liệu, học phần chưa hiểu
Bước 5: ĐƠN GIẢN HÓA thêm nữa, dùng ví dụ/analogies
```

---

## Template

### Chủ đề: [TÊN MODULE - TÊN CONCEPT]
**Ngày học**: _______________
**Lần Feynman thứ**: 1 / 2 / 3

#### Giải thích đơn giản:
> Viết ở đây - tưởng tượng bạn đang giải thích cho em nhỏ 12 tuổi.
> Không dùng thuật ngữ chuyên môn (hoặc nếu dùng thì phải giải thích).
>
> _________________________________________________
> _________________________________________________
> _________________________________________________

#### Ví dụ thực tế:
> Liên hệ với đời thường để dễ hiểu hơn.
>
> _________________________________________________
> _________________________________________________

#### Lỗ hổng phát hiện:
> Chỗ nào bạn không giải thích được? Chỗ nào phải "lươn"?
>
> - [ ] _________________________________________________
> - [ ] _________________________________________________

#### Sau khi học lại:
> Giải thích lại phần lỗ hổng:
>
> _________________________________________________
> _________________________________________________

#### Tự đánh giá (1-5):
- Hiểu concept: ___/5
- Giải thích được: ___/5
- Liên kết với LLM: ___/5

---

## Ví Dụ Đã Hoàn Thành

### Chủ đề: Module 08 - Attention Mechanism
**Ngày học**: Tuần 8, Thứ 6
**Lần Feynman thứ**: 1

#### Giải thích đơn giản:
> Imagine bạn đang ở thư viện tìm sách. Attention giống như cách bạn TÌM
> sách vậy:
>
> - Bạn có CÂU HỎI trong đầu (Query): "Tôi cần sách về Python"
> - Mỗi quyển sách có NHÃN (Key): "Lập trình Python", "Nấu ăn", "Toán"...
> - Bạn SO SÁNH câu hỏi với nhãn → quyển nào KHỚP nhất → bạn NHÌN KỸ hơn
> - NỘI DUNG quyển sách chính là Value
>
> Attention = tìm Key khớp với Query → lấy Value tương ứng
>
> Multi-head = nhiều người cùng tìm sách, mỗi người tìm theo tiêu chí
> khác nhau (người tìm theo thể loại, người tìm theo tác giả, người tìm
> theo năm xuất bản). Ghép kết quả lại → tìm được toàn diện hơn!

#### Ví dụ thực tế:
> Khi đọc câu "Con mèo ngồi trên chiếu vì NÓ thích chỗ ấm":
> - "NÓ" (Query) cần tìm xem nó chỉ ai
> - Attention score cao nhất giữa "NÓ" và "Con mèo"
> - → Model hiểu "NÓ" = "Con mèo"

#### Lỗ hổng phát hiện:
> - [x] Tại sao cần chia cho √d? → Ổn định gradient, tránh softmax saturation
> - [ ] KV-Cache cụ thể implement thế nào?

#### Tự đánh giá (1-5):
- Hiểu concept: 4/5
- Giải thích được: 4/5
- Liên kết với LLM: 3/5

---

## Danh Sách Chủ Đề Cần Feynman

Mỗi module, viết ít nhất 1 Feynman note cho concept quan trọng nhất:

```
[ ] Module 01: "Tensor là gì và tại sao LLM cần tensor?"
[ ] Module 02: "Tokenization: từ text đến số"
[ ] Module 03: "BPE: cách LLM học cách chia từ"
[ ] Module 04: "Computational graph: bản đồ phép tính"
[ ] Module 05: "Beam search: tìm câu trả lời tốt nhất"
[ ] Module 06: "Dynamic Programming: đừng tính lại!"
[ ] Module 07: "Sampling: cách LLM chọn từ tiếp theo"
[ ] Module 08: "Attention: LLM chú ý vào đâu?"
[ ] Module 09: "Backprop: LLM học từ sai lầm thế nào?"
[ ] Module 10: "Optimization: tìm con đường xuống đáy"
```
