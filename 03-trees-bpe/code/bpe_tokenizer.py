"""
Module 03: Trees & BPE
Implement Trie và Byte-Pair Encoding tokenizer
"""
from collections import Counter, defaultdict


# === 1. Trie ===

class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False
        self.token_id = -1


class Trie:
    """Trie cho vocabulary prefix matching"""

    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str, token_id: int = -1):
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        node.is_end = True
        node.token_id = token_id

    def search(self, word: str) -> bool:
        node = self.root
        for char in word:
            if char not in node.children:
                return False
            node = node.children[char]
        return node.is_end

    def starts_with(self, prefix: str) -> bool:
        node = self.root
        for char in prefix:
            if char not in node.children:
                return False
            node = node.children[char]
        return True

    def longest_prefix_match(self, text: str, start: int = 0) -> tuple:
        """Tìm token dài nhất match từ vị trí start"""
        node = self.root
        last_match = (None, start)
        for i in range(start, len(text)):
            if text[i] not in node.children:
                break
            node = node.children[text[i]]
            if node.is_end:
                last_match = (node.token_id, i + 1)
        return last_match


# === 2. BPE Tokenizer ===

class BPETokenizer:
    """Byte-Pair Encoding tokenizer đơn giản"""

    def __init__(self, vocab_size: int = 300):
        self.vocab_size = vocab_size
        self.merges = []  # list of (pair, new_token)
        self.vocab = {}   # token → id

    def _get_word_freqs(self, corpus: list) -> dict:
        """Đếm tần suất mỗi từ, split thành characters"""
        word_freqs = Counter()
        for text in corpus:
            for word in text.strip().split():
                # Thêm </w> đánh dấu cuối từ
                word_freqs[" ".join(list(word)) + " </w>"] += 1
        return dict(word_freqs)

    def _get_pair_freqs(self, word_freqs: dict) -> dict:
        """Đếm tần suất mọi cặp ký tự kề nhau"""
        pair_freqs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pair_freqs[(symbols[i], symbols[i + 1])] += freq
        return pair_freqs

    def _merge_pair(self, word_freqs: dict, pair: tuple) -> dict:
        """Ghép một cặp trong tất cả các từ"""
        new_word_freqs = {}
        bigram = " ".join(pair)
        replacement = "".join(pair)

        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq

        return new_word_freqs

    def train(self, corpus: list):
        """Train BPE trên corpus"""
        word_freqs = self._get_word_freqs(corpus)

        # Khởi tạo vocab với tất cả characters
        all_chars = set()
        for word in word_freqs:
            all_chars.update(word.split())

        self.vocab = {char: idx for idx, char in enumerate(sorted(all_chars))}
        next_id = len(self.vocab)

        # Iterative merging
        num_merges = self.vocab_size - len(self.vocab)
        for i in range(num_merges):
            pair_freqs = self._get_pair_freqs(word_freqs)
            if not pair_freqs:
                break

            # Tìm cặp phổ biến nhất
            best_pair = max(pair_freqs, key=pair_freqs.get)
            new_token = "".join(best_pair)

            # Merge
            word_freqs = self._merge_pair(word_freqs, best_pair)
            self.merges.append(best_pair)
            self.vocab[new_token] = next_id
            next_id += 1

            if (i + 1) % 50 == 0:
                print(f"  Merge {i+1}/{num_merges}: "
                      f"'{best_pair[0]}' + '{best_pair[1]}' → "
                      f"'{new_token}' (freq={pair_freqs[best_pair]})")

        print(f"  Final vocab size: {len(self.vocab)}")

    def tokenize(self, text: str) -> list:
        """Tokenize text bằng learned merges"""
        tokens = []
        for word in text.strip().split():
            # Split thành characters
            symbols = list(word) + ["</w>"]

            # Áp dụng merges theo thứ tự
            for pair in self.merges:
                i = 0
                while i < len(symbols) - 1:
                    if symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                        symbols = symbols[:i] + ["".join(pair)] + symbols[i + 2:]
                    else:
                        i += 1

            tokens.extend(symbols)

        return tokens

    def encode(self, text: str) -> list:
        """Text → token IDs"""
        tokens = self.tokenize(text)
        unk_id = len(self.vocab)  # OOV
        return [self.vocab.get(t, unk_id) for t in tokens]


# === DEMO ===

if __name__ == "__main__":
    print("=" * 50)
    print("Module 03: Trees & BPE Demo")
    print("=" * 50)

    # 1. Trie
    print("\n--- Trie ---")
    trie = Trie()
    words = ["apple", "app", "application", "banana", "band"]
    for i, w in enumerate(words):
        trie.insert(w, token_id=i)

    print(f"  search('app'): {trie.search('app')}")        # True
    print(f"  search('ap'): {trie.search('ap')}")           # False
    print(f"  starts_with('app'): {trie.starts_with('app')}")  # True
    print(f"  starts_with('ban'): {trie.starts_with('ban')}")  # True
    print(f"  starts_with('xyz'): {trie.starts_with('xyz')}")  # False

    match = trie.longest_prefix_match("application_server")
    print(f"  longest_prefix_match('application_server'): "
          f"token_id={match[0]}, end_pos={match[1]}")

    # 2. BPE
    print("\n--- BPE Tokenizer ---")
    corpus = [
        "low lower lowest",
        "new newer newest",
        "low low low lower lower",
        "the lower the better",
        "new new newest low"
    ] * 10  # Nhân lên cho đủ frequency

    bpe = BPETokenizer(vocab_size=100)
    print("Training BPE...")
    bpe.train(corpus)

    test = "lower newest"
    tokens = bpe.tokenize(test)
    ids = bpe.encode(test)
    print(f"\n  Input: '{test}'")
    print(f"  Tokens: {tokens}")
    print(f"  IDs: {ids}")

    print("\n--- Done! ---")
