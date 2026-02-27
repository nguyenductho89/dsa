# Flashcards: Hash Tables & Tokenization

---

## Card 1: Hash Function
**Q: Hash function là gì? 3 tính chất quan trọng?**

<details>
<summary>Xem đáp án</summary>

Hash function: ánh xạ dữ liệu kích thước bất kỳ → giá trị kích thước cố định.

3 tính chất:
1. **Deterministic**: cùng input → luôn cùng output
2. **Uniform distribution**: phân bố đều → ít collision
3. **Fast**: tính toán nhanh O(1)

VD: hash("hello") → 2043891 → index = 2043891 % table_size

</details>

---

## Card 2: Collision
**Q: Collision xảy ra khi nào? 2 cách xử lý chính?**

<details>
<summary>Xem đáp án</summary>

Collision: 2 key khác nhau cho cùng hash value (cùng index).

1. **Chaining**: Mỗi slot chứa linked list → thêm vào cuối list
   - Ưu: đơn giản, không giới hạn
   - Nhược: dùng thêm bộ nhớ cho pointers

2. **Open Addressing**: Tìm slot trống tiếp theo
   - Linear probing: i+1, i+2, i+3...
   - Quadratic probing: i+1, i+4, i+9...
   - Nhược: clustering problem

</details>

---

## Card 3: LLM Vocabulary
**Q: Vocabulary trong LLM được lưu trữ bằng DSA nào? Tại sao?**

<details>
<summary>Xem đáp án</summary>

**Hash Table** (dictionary/map):
- Key = token string ("hello", "##ing", "<pad>")
- Value = token ID (integer)

Tại sao: Cần lookup O(1) vì:
- Tokenization xảy ra trước MỌI inference
- Vocabulary lớn (32K-100K+ tokens)
- Cần encode VÀ decode nhanh

VD GPT-2: vocab size = 50,257 tokens

</details>

---

## Card 4: Tokenization Pipeline
**Q: Mô tả pipeline tokenization từ raw text → token IDs?**

<details>
<summary>Xem đáp án</summary>

```
"Hello world"
    → Pre-tokenize: ["Hello", " world"]
    → BPE/WordPiece: ["Hel", "lo", " wor", "ld"]
    → Vocab lookup (hash table): [1532, 798, 2456, 312]
    → Add special tokens: [101, 1532, 798, 2456, 312, 102]
                           [CLS] ...tokens...            [SEP]
```

Bước vocab lookup chính là **hash table lookup** O(1) cho mỗi token.

</details>

---

## Card 5: Load Factor
**Q: Load factor là gì? Tại sao cần resize hash table?**

<details>
<summary>Xem đáp án</summary>

Load factor α = n/m (n = số phần tử, m = kích thước bảng)

- α < 0.7: hiệu suất tốt
- α > 0.7: nhiều collision → chậm dần
- α → 1: gần O(n) thay vì O(1)

Resize: khi α vượt ngưỡng → tạo bảng mới gấp đôi → rehash tất cả
→ Amortized O(1)

</details>

---

## Card 6: Encode vs Decode
**Q: Sự khác nhau giữa encode và decode trong tokenizer?**

<details>
<summary>Xem đáp án</summary>

**Encode** (text → IDs): Dùng hash table `{string → int}`
```python
vocab = {"hello": 42, "world": 99}
encode("hello") → 42  # hash lookup
```

**Decode** (IDs → text): Dùng array `int → string`
```python
id_to_token = ["<pad>", ..., "hello", ..., "world", ...]
decode(42) → id_to_token[42] → "hello"  # array indexing
```

Encode = hash table, Decode = array → cả hai đều O(1)!

</details>

---

## Card 7: Thực hành
**Q: Implement một hash table đơn giản bằng Python (không dùng dict)?**

<details>
<summary>Xem đáp án</summary>

```python
class SimpleHashTable:
    def __init__(self, size=1024):
        self.size = size
        self.table = [[] for _ in range(size)]  # chaining

    def _hash(self, key):
        return hash(key) % self.size

    def put(self, key, value):
        idx = self._hash(key)
        for i, (k, v) in enumerate(self.table[idx]):
            if k == key:
                self.table[idx][i] = (key, value)
                return
        self.table[idx].append((key, value))

    def get(self, key):
        idx = self._hash(key)
        for k, v in self.table[idx]:
            if k == key:
                return v
        return None

# Dùng như vocabulary
vocab = SimpleHashTable()
vocab.put("hello", 42)
vocab.put("world", 99)
print(vocab.get("hello"))  # 42
```

</details>
