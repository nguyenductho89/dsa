# Bài Tập: Arrays & Tensors

## Bài 1 (Cơ bản): Array Indexing
Cho array `a = [10, 20, 30, 40, 50]`. Viết code lấy:
- Phần tử thứ 3
- 3 phần tử đầu
- Các phần tử ở vị trí chẵn

## Bài 2 (Trung bình): Embedding Lookup
Implement hàm `my_embedding(vocab_size, dim, token_ids)`:
- Tạo bảng embedding random
- Tra bảng cho list token_ids
- Trả về tensor shape (len(token_ids), dim)

## Bài 3 (Nâng cao): Implement Matmul
Implement matrix multiplication KHÔNG dùng numpy.matmul:
- Dùng 3 vòng for lồng nhau
- Kiểm tra kết quả bằng np.allclose vs np.matmul

## Bài 4 (LLM): Attention Score
Cho Q shape (2, 4, 64) và K shape (2, 4, 64):
- Tính QK^T bằng einsum
- Tính QK^T bằng matmul + transpose
- Verify hai kết quả giống nhau

## Bài 5 (Challenge): Batch Processing
Viết hàm xử lý batch input cho LLM:
- Input: list of sentences (strings)
- Output: padded tensor shape (batch, max_seq_len, embed_dim)
- Padding: dùng 0 vectors cho positions thiếu
