# Flashcards: Dynamic Programming

---

## Card 1: DP Concept
**Q: 2 điều kiện để dùng Dynamic Programming?**

<details>
<summary>Xem đáp án</summary>

1. **Optimal Substructure**: Lời giải tối ưu của bài toán lớn chứa lời giải tối ưu của bài toán con
2. **Overlapping Subproblems**: Các bài toán con được giải lặp lại nhiều lần

VD Fibonacci: fib(5) = fib(4) + fib(3)
- Optimal substructure: có (tổng 2 số trước)
- Overlapping: fib(3) được tính ở cả fib(5) và fib(4)

Không có overlap → dùng Divide & Conquer (merge sort)

</details>

---

## Card 2: Memoization vs Tabulation
**Q: Top-down (Memoization) vs Bottom-up (Tabulation)?**

<details>
<summary>Xem đáp án</summary>

**Top-down (Memoization)**:
- Đệ quy + cache kết quả
- Chỉ tính subproblems CẦN THIẾT
- Dễ viết, dễ hiểu
```python
cache = {}
def fib(n):
    if n in cache: return cache[n]
    cache[n] = fib(n-1) + fib(n-2)
    return cache[n]
```

**Bottom-up (Tabulation)**:
- Vòng lặp, điền bảng từ nhỏ → lớn
- Tính TẤT CẢ subproblems
- Không dùng stack đệ quy → tốt hơn cho n lớn
```python
def fib(n):
    dp = [0] * (n+1)
    dp[1] = 1
    for i in range(2, n+1):
        dp[i] = dp[i-1] + dp[i-2]
    return dp[n]
```

</details>

---

## Card 3: Viterbi Algorithm
**Q: Viterbi algorithm giải quyết bài toán gì? Dùng DP như thế nào?**

<details>
<summary>Xem đáp án</summary>

**Bài toán**: Tìm chuỗi trạng thái tốt nhất trong Hidden Markov Model.

**DP formulation**:
- `dp[t][s]` = xác suất cao nhất để đến trạng thái s tại thời điểm t
- `dp[t][s] = max over all s'( dp[t-1][s'] × transition(s'→s) × emission(s, obs_t) )`
- `backtrack[t][s]` = trạng thái trước đó tốt nhất

**Trong NLP**: POS tagging, named entity recognition
- States = tags (Noun, Verb, Adj...)
- Observations = words
- Tìm tag sequence tốt nhất cho câu

Complexity: O(T × S²) thay vì O(S^T) brute force

</details>

---

## Card 4: DP trong LLM
**Q: DP xuất hiện ở đâu trong LLM pipeline?**

<details>
<summary>Xem đáp án</summary>

1. **KV-Cache** = dạng memoization
   - Key, Value đã tính cho tokens trước → lưu lại
   - Token mới chỉ cần tính Q mới, dùng lại K,V cũ
   - Tránh tính lại O(n²) mỗi bước → O(n)

2. **Beam Search** = DP trên sequences
   - dp[step][beam] = best partial sequence score
   - Mỗi bước mở rộng từ bước trước

3. **CTC Decoding** (speech-to-text)
   - DP để merge repeated characters + blanks

4. **Constrained Decoding**
   - DP để đảm bảo output tuân theo grammar/format

</details>

---

## Card 5: LCS/Edit Distance
**Q: Edit Distance (Levenshtein) dùng DP thế nào? Ứng dụng NLP?**

<details>
<summary>Xem đáp án</summary>

**Edit Distance**: Số phép biến đổi tối thiểu (insert, delete, replace) để chuyển string A → string B.

**DP table**:
```
dp[i][j] = edit_distance(A[:i], B[:j])
dp[i][j] = min(
    dp[i-1][j] + 1,      # delete from A
    dp[i][j-1] + 1,       # insert to A
    dp[i-1][j-1] + cost   # replace (cost=0 if A[i]==B[j])
)
```

**Ứng dụng NLP**:
- Spell checking: gợi ý từ gần nhất
- Machine translation evaluation (BLEU, TER)
- Fuzzy string matching trong search

</details>

---

## Card 6: Optimize Space
**Q: Khi nào có thể tối ưu space DP từ O(n²) xuống O(n)?**

<details>
<summary>Xem đáp án</summary>

Khi `dp[i]` chỉ phụ thuộc vào `dp[i-1]` (hàng trước):
→ Chỉ cần giữ 2 hàng (current + previous)

```python
# Fibonacci: O(1) space
def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

# Edit distance: O(min(m,n)) space
# Giữ 2 hàng thay vì bảng m×n
```

Trong LLM: KV-Cache cũng tương tự - chỉ lưu K,V cần thiết, không lưu intermediate computations.

</details>
