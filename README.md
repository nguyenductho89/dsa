# DSA & Algorithms cho LLM - Lộ Trình Học Tập Toàn Diện

> Lộ trình học Data Structures & Algorithms được sử dụng trong Large Language Models,
> tích hợp 7 phương pháp ghi nhớ khoa học.

## Tổng Quan Lộ Trình

```
Thời gian: 10 tuần (linh hoạt)
Mỗi tuần: 5-6 ngày học, mỗi ngày 2-3 Pomodoro (50-75 phút)
Mục tiêu: Hiểu sâu DSA nền tảng của LLM, có thể implement và giải thích được
```

---

## Cấu Trúc 10 Module

| Tuần | Module | Chủ đề | Ứng dụng trong LLM |
|------|--------|--------|---------------------|
| 1 | 01 | Arrays & Tensor Operations | Biểu diễn dữ liệu, embedding vectors |
| 2 | 02 | Hash Tables & Tokenization | Vocabulary lookup, token mapping |
| 3 | 03 | Trees & BPE | Byte-Pair Encoding, Trie cho tokenizer |
| 4 | 04 | Graphs & Computational Graphs | Forward/backward pass, model architecture |
| 5 | 05 | Heaps & Beam Search | Top-k decoding, priority-based generation |
| 6 | 06 | Dynamic Programming | Beam search optimization, Viterbi algorithm |
| 7 | 07 | Sorting & Sampling | Top-k sampling, Top-p (nucleus) sampling |
| 8 | 08 | Attention Mechanism | Self-attention, Multi-head attention, KV-cache |
| 9 | 09 | Backpropagation | Chain rule trên computational graph |
| 10 | 10 | Optimization Algorithms | SGD, Adam, Learning rate scheduling |

---

## 7 Phương Pháp Ghi Nhớ Tích Hợp

### 1. Lặp Lại Ngắt Quãng (Spaced Repetition)
- **File**: [`spaced-repetition/schedule.md`](spaced-repetition/schedule.md)
- **Cách dùng**: Sau mỗi module, ôn tập theo lịch: 1 ngày → 3 ngày → 1 tuần → 2 tuần → 1 tháng
- **Công cụ**: Flashcards trong mỗi thư mục module

### 2. Chủ Động Gợi Nhớ (Active Recall)
- **File**: Thư mục `flashcards/` trong mỗi module
- **Cách dùng**: Đóng tài liệu, tự trả lời câu hỏi, sau đó kiểm tra đáp án
- **Quy tắc**: Viết câu trả lời ra giấy/file TRƯỚC khi xem đáp án

### 3. Sơ Đồ Tư Duy (Mind Map)
- **File**: [`mind-maps/`](mind-maps/)
- **Cách dùng**: Vẽ sơ đồ kết nối giữa DSA ↔ LLM components
- **Trung tâm**: "LLM" ở giữa, các nhánh là modules

### 4. Cung Điện Ký Ức (Method of Loci)
- **File**: [`memory-palace/palace-guide.md`](memory-palace/palace-guide.md)
- **Cách dùng**: Mỗi phòng trong "ngôi nhà" = 1 module DSA
- **Hình dung**: Đi từ cửa trước (Arrays) đến sân thượng (Optimization)

### 5. Kỹ Thuật Pomodoro
- **File**: [`pomodoro-sessions/`](pomodoro-sessions/)
- **Cách dùng**: 25 phút học → 5 phút nghỉ → lặp lại
- **Cấu trúc mỗi Pomodoro**: Đọc lý thuyết → Code → Flashcard

### 6. Kỹ Thuật Feynman
- **File**: [`feynman-notes/`](feynman-notes/)
- **Cách dùng**: Sau mỗi module, giải thích lại bằng ngôn ngữ đơn giản
- **Template**: Có sẵn trong thư mục

### 7. Liên Tưởng & Chơi Chữ (Mnemonics)
- **File**: [`mnemonics/all-mnemonics.md`](mnemonics/all-mnemonics.md)
- **Cách dùng**: Câu nói, hình ảnh, story để nhớ concepts
- **Ví dụ**: "HASH = Hộp Ấn Số Hóa" cho Hash Table

---

## Cấu Trúc Thư Mục

```
dsa/
├── README.md                          # File này
├── 01-arrays-tensors/                 # Tuần 1
│   ├── code/                          # Code implementation
│   ├── exercises/                     # Bài tập thực hành
│   └── flashcards/                    # Active Recall cards
├── 02-hash-tables-tokenization/       # Tuần 2
├── 03-trees-bpe/                      # Tuần 3
├── 04-graphs-computation/             # Tuần 4
├── 05-heaps-beam-search/              # Tuần 5
├── 06-dynamic-programming/            # Tuần 6
├── 07-sorting-sampling/               # Tuần 7
├── 08-attention-mechanism/            # Tuần 8
├── 09-backpropagation/                # Tuần 9
├── 10-optimization-algorithms/        # Tuần 10
├── mind-maps/                         # Sơ đồ tư duy
├── memory-palace/                     # Cung điện ký ức
├── pomodoro-sessions/                 # Kế hoạch Pomodoro
├── feynman-notes/                     # Ghi chú Feynman
├── mnemonics/                         # Câu ghi nhớ
└── spaced-repetition/                 # Lịch ôn tập
```

---

## Cách Bắt Đầu

1. **Đọc** file này để nắm tổng quan
2. **Xem** [`spaced-repetition/schedule.md`](spaced-repetition/schedule.md) để hiểu lịch ôn tập
3. **Bắt đầu** Module 01: Arrays & Tensors
4. **Theo dõi** tiến độ trong file `progress.md` (tự tạo)
5. **Ôn tập** theo lịch Spaced Repetition

> "Học mà không ôn tập thì như xây nhà trên cát" - Ngạn ngữ
