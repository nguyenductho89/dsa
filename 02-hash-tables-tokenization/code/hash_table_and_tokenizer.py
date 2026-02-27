"""
Module 02: Hash Tables & Tokenization
Implement hash table và simple tokenizer
"""


# === 1. Hash Table từ đầu ===

class HashTable:
    """Hash table với chaining cho collision resolution"""

    def __init__(self, size=1024):
        self.size = size
        self.table = [[] for _ in range(size)]
        self.count = 0

    def _hash(self, key: str) -> int:
        """Simple hash function (DJB2 algorithm)"""
        h = 5381
        for char in key:
            h = ((h << 5) + h) + ord(char)  # h * 33 + ord(char)
        return h % self.size

    def put(self, key: str, value):
        idx = self._hash(key)
        # Check if key exists, update
        for i, (k, v) in enumerate(self.table[idx]):
            if k == key:
                self.table[idx][i] = (key, value)
                return
        # New key
        self.table[idx].append((key, value))
        self.count += 1

    def get(self, key: str):
        idx = self._hash(key)
        for k, v in self.table[idx]:
            if k == key:
                return v
        return None

    def load_factor(self) -> float:
        return self.count / self.size


# === 2. Simple Vocabulary (dùng Hash Table) ===

class Vocabulary:
    """Vocabulary mapping giống tokenizer đơn giản"""

    def __init__(self):
        self.token_to_id = {}  # encode: string → int
        self.id_to_token = []  # decode: int → string (array lookup)
        # Special tokens
        self._add_token("<pad>")
        self._add_token("<unk>")
        self._add_token("<bos>")
        self._add_token("<eos>")

    def _add_token(self, token: str) -> int:
        if token not in self.token_to_id:
            idx = len(self.id_to_token)
            self.token_to_id[token] = idx  # Hash table lookup
            self.id_to_token.append(token)  # Array lookup
            return idx
        return self.token_to_id[token]

    def encode(self, tokens: list) -> list:
        """tokens → IDs (hash table lookup)"""
        unk_id = self.token_to_id["<unk>"]
        return [self.token_to_id.get(t, unk_id) for t in tokens]

    def decode(self, ids: list) -> list:
        """IDs → tokens (array indexing)"""
        return [self.id_to_token[i] for i in ids]

    @property
    def size(self):
        return len(self.id_to_token)


# === 3. Simple Word Tokenizer ===

class SimpleTokenizer:
    """Tokenizer đơn giản: split by space + vocabulary lookup"""

    def __init__(self):
        self.vocab = Vocabulary()

    def train(self, texts: list):
        """Xây vocabulary từ danh sách text"""
        for text in texts:
            for word in text.lower().split():
                self.vocab._add_token(word)

    def tokenize(self, text: str) -> list:
        """Text → token IDs"""
        words = text.lower().split()
        return self.vocab.encode(words)

    def detokenize(self, ids: list) -> str:
        """Token IDs → text"""
        return " ".join(self.vocab.decode(ids))


# === DEMO ===

if __name__ == "__main__":
    print("=" * 50)
    print("Module 02: Hash Tables & Tokenization Demo")
    print("=" * 50)

    # 1. Hash Table
    print("\n--- Hash Table ---")
    ht = HashTable(size=16)
    words = ["hello", "world", "attention", "transformer", "embedding"]
    for i, word in enumerate(words):
        ht.put(word, i * 100)
    for word in words:
        print(f"  ht['{word}'] = {ht.get(word)}")
    print(f"  Load factor: {ht.load_factor():.2f}")

    # 2. Vocabulary
    print("\n--- Vocabulary ---")
    vocab = Vocabulary()
    tokens = ["the", "cat", "sat", "on", "the", "mat"]
    for t in tokens:
        vocab._add_token(t)

    ids = vocab.encode(["the", "cat", "unknown_word"])
    print(f"  Encode ['the', 'cat', 'unknown_word']: {ids}")
    print(f"  Decode {ids}: {vocab.decode(ids)}")
    print(f"  Vocab size: {vocab.size}")

    # 3. Tokenizer
    print("\n--- Simple Tokenizer ---")
    tokenizer = SimpleTokenizer()
    corpus = [
        "the cat sat on the mat",
        "the dog ran in the park",
        "attention is all you need"
    ]
    tokenizer.train(corpus)

    text = "the cat ran"
    ids = tokenizer.tokenize(text)
    recovered = tokenizer.detokenize(ids)
    print(f"  Input: '{text}'")
    print(f"  Token IDs: {ids}")
    print(f"  Recovered: '{recovered}'")
    print(f"  Vocab size: {tokenizer.vocab.size}")

    print("\n--- Done! ---")
