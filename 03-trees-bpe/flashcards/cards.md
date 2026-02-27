# Flashcards: Trees & BPE

---

## Card 1: Binary Tree
**Q: Binary Tree là gì? Các cách duyệt (traversal) chính?**

<details>
<summary>Xem đáp án</summary>

Binary Tree: mỗi node có tối đa 2 con (left, right).

3 cách duyệt:
- **Inorder** (LNR): left → node → right → cho kết quả sorted (BST)
- **Preorder** (NLR): node → left → right → copy cây
- **Postorder** (LRN): left → right → node → xóa cây, tính expression

Nhớ: vị trí chữ **N** (Node) cho biết thứ tự duyệt.

</details>

---

## Card 2: Trie
**Q: Trie khác gì Binary Tree? Ứng dụng trong NLP?**

<details>
<summary>Xem đáp án</summary>

| | Binary Tree | Trie |
|---|---|---|
| Children | Tối đa 2 | Tối đa N (alphabet size) |
| Edge | Không có label | Mỗi edge = 1 ký tự |
| Search | O(log n) BST | O(m) m = chiều dài key |
| Dùng cho | So sánh giá trị | Tìm kiếm prefix |

Ứng dụng NLP:
- Autocomplete: tìm tất cả từ bắt đầu bằng prefix
- Vocabulary storage: kiểm tra từ có trong vocab
- BPE: lưu merge rules

</details>

---

## Card 3: BPE Algorithm
**Q: Mô tả các bước của Byte-Pair Encoding (BPE)?**

<details>
<summary>Xem đáp án</summary>

1. **Khởi tạo**: Vocabulary = tất cả ký tự đơn + special tokens
2. **Đếm**: Đếm tần suất mọi cặp ký tự kề nhau trong corpus
3. **Ghép**: Ghép cặp có tần suất cao nhất thành token mới
4. **Cập nhật**: Thêm token mới vào vocab, cập nhật corpus
5. **Lặp**: Quay lại bước 2, cho đến khi đạt vocab_size mong muốn

VD: "low lower lowest"
→ Cặp ('l','o') phổ biến nhất → ghép thành 'lo'
→ Cặp ('lo','w') phổ biến nhất → ghép thành 'low'
→ ...

</details>

---

## Card 4: BPE vs WordPiece
**Q: BPE (GPT) và WordPiece (BERT) khác nhau thế nào?**

<details>
<summary>Xem đáp án</summary>

| | BPE | WordPiece |
|---|---|---|
| Dùng bởi | GPT, RoBERTa, LLaMA | BERT, DistilBERT |
| Tiêu chí merge | **Tần suất** (cặp nào xuất hiện nhiều nhất) | **Likelihood** (cặp nào tăng likelihood nhiều nhất) |
| Subword prefix | Ġ cho space (GPT) | ## cho continuation (BERT) |
| VD | "playing" → ["play", "ing"] | "playing" → ["play", "##ing"] |

Cả hai đều: bottom-up merge, bắt đầu từ characters.

</details>

---

## Card 5: Tại sao Subword?
**Q: Tại sao LLM dùng subword tokenization thay vì word-level hoặc char-level?**

<details>
<summary>Xem đáp án</summary>

**Word-level**: Vocab quá lớn, không handle OOV (out-of-vocabulary)
**Char-level**: Sequence quá dài, mất ngữ nghĩa từ

**Subword = sweet spot**:
- Vocab vừa phải (32K-100K)
- Xử lý được từ mới: "unforgettable" → ["un", "forget", "table"]
- Sequence không quá dài
- Giữ được ngữ nghĩa: "playing" → "play" + "ing"

GPT-2: 50,257 tokens
LLaMA: 32,000 tokens

</details>

---

## Card 6: Trie Implementation
**Q: Implement Trie insert và search cho vocabulary lookup?**

<details>
<summary>Xem đáp án</summary>

```python
class TrieNode:
    def __init__(self):
        self.children = {}
        self.token_id = -1  # -1 = not end of token

class VocabTrie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, token, token_id):
        node = self.root
        for char in token:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.token_id = token_id

    def longest_match(self, text, start):
        """Tìm token dài nhất match từ vị trí start"""
        node = self.root
        last_match = (-1, start)
        for i in range(start, len(text)):
            if text[i] not in node.children:
                break
            node = node.children[text[i]]
            if node.token_id != -1:
                last_match = (node.token_id, i + 1)
        return last_match
```

</details>
