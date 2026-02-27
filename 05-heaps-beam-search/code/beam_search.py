"""
Module 05: Heaps & Beam Search
Implement Heap và Beam Search for text generation
"""
import heapq
import numpy as np


# === 1. Min-Heap from scratch ===

class MinHeap:
    """Min-Heap implementation để hiểu concept"""

    def __init__(self):
        self.heap = []

    def _parent(self, i):
        return (i - 1) // 2

    def _left(self, i):
        return 2 * i + 1

    def _right(self, i):
        return 2 * i + 2

    def _sift_up(self, i):
        """Di chuyển element lên đúng vị trí"""
        while i > 0 and self.heap[i] < self.heap[self._parent(i)]:
            p = self._parent(i)
            self.heap[i], self.heap[p] = self.heap[p], self.heap[i]
            i = p

    def _sift_down(self, i):
        """Di chuyển element xuống đúng vị trí"""
        size = len(self.heap)
        smallest = i
        left = self._left(i)
        right = self._right(i)

        if left < size and self.heap[left] < self.heap[smallest]:
            smallest = left
        if right < size and self.heap[right] < self.heap[smallest]:
            smallest = right

        if smallest != i:
            self.heap[i], self.heap[smallest] = self.heap[smallest], self.heap[i]
            self._sift_down(smallest)

    def insert(self, val):
        """O(log n)"""
        self.heap.append(val)
        self._sift_up(len(self.heap) - 1)

    def extract_min(self):
        """O(log n)"""
        if not self.heap:
            return None
        min_val = self.heap[0]
        last = self.heap.pop()
        if self.heap:
            self.heap[0] = last
            self._sift_down(0)
        return min_val

    def peek(self):
        """O(1)"""
        return self.heap[0] if self.heap else None

    def size(self):
        return len(self.heap)


# === 2. Beam Search ===

def beam_search(
    predict_fn,
    start_token: int,
    eos_token: int,
    beam_size: int = 3,
    max_length: int = 20,
    length_penalty: float = 0.6,
):
    """
    Beam Search for text generation

    predict_fn: function(sequence) → log_probs (vocab_size,)
    start_token: BOS token ID
    eos_token: EOS token ID
    beam_size: number of beams to keep
    max_length: maximum sequence length
    length_penalty: α for length normalization
    """
    # Each beam: (score, sequence)
    # score = sum of log probs (negative, larger = better, but we negate for min-heap)
    beams = [(0.0, [start_token])]
    completed = []

    for step in range(max_length):
        all_candidates = []

        for score, seq in beams:
            if seq[-1] == eos_token:
                # Length-normalized score
                norm_score = score / (len(seq) ** length_penalty)
                completed.append((norm_score, seq))
                continue

            # Get next token probabilities
            log_probs = predict_fn(seq)

            # Expand with top beam_size tokens
            top_indices = np.argsort(log_probs)[-beam_size:]

            for token_id in top_indices:
                new_score = score + log_probs[token_id]
                new_seq = seq + [token_id]
                all_candidates.append((new_score, new_seq))

        if not all_candidates:
            break

        # Keep top beam_size candidates (highest scores)
        # Sort by score descending
        all_candidates.sort(key=lambda x: x[0], reverse=True)
        beams = all_candidates[:beam_size]

    # Add remaining beams to completed
    for score, seq in beams:
        norm_score = score / (len(seq) ** length_penalty)
        completed.append((norm_score, seq))

    # Return best sequence
    if completed:
        completed.sort(key=lambda x: x[0], reverse=True)
        return completed[0][1], completed[0][0]

    return beams[0][1], beams[0][0]


# === DEMO ===

if __name__ == "__main__":
    np.random.seed(42)
    print("=" * 50)
    print("Module 05: Heaps & Beam Search Demo")
    print("=" * 50)

    # 1. MinHeap Demo
    print("\n--- MinHeap ---")
    heap = MinHeap()
    values = [5, 3, 8, 1, 9, 2, 7]
    print(f"  Insert order: {values}")

    for v in values:
        heap.insert(v)
    print(f"  Heap array: {heap.heap}")

    print(f"  Extract min order: ", end="")
    while heap.size() > 0:
        print(f"{heap.extract_min()} ", end="")
    print()  # Should be: 1 2 3 5 7 8 9

    # 2. Beam Search Demo
    print("\n--- Beam Search ---")
    vocab = ["<bos>", "the", "a", "cat", "dog", "sat", "ran", "on", "mat", "<eos>"]
    BOS, EOS = 0, 9

    # Fake "model" - simple bigram probabilities
    # P(next | current)
    transition_logprobs = np.log(np.array([
        # bos   the    a    cat   dog   sat   ran    on   mat   eos
        [0.01, 0.40, 0.30, 0.05, 0.05, 0.02, 0.02, 0.05, 0.05, 0.05],  # bos
        [0.01, 0.02, 0.02, 0.30, 0.30, 0.05, 0.05, 0.10, 0.10, 0.05],  # the
        [0.01, 0.02, 0.02, 0.30, 0.30, 0.05, 0.05, 0.10, 0.10, 0.05],  # a
        [0.01, 0.05, 0.05, 0.02, 0.02, 0.40, 0.30, 0.05, 0.05, 0.05],  # cat
        [0.01, 0.05, 0.05, 0.02, 0.02, 0.30, 0.40, 0.05, 0.05, 0.05],  # dog
        [0.01, 0.05, 0.05, 0.05, 0.05, 0.02, 0.02, 0.40, 0.05, 0.30],  # sat
        [0.01, 0.05, 0.05, 0.05, 0.05, 0.02, 0.02, 0.40, 0.05, 0.30],  # ran
        [0.01, 0.20, 0.20, 0.05, 0.05, 0.05, 0.05, 0.02, 0.30, 0.07],  # on
        [0.01, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.02, 0.62],  # mat
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.91],  # eos
    ]))

    def fake_predict(sequence):
        last_token = sequence[-1]
        return transition_logprobs[last_token]

    # Run beam search with different beam sizes
    for beam_size in [1, 3, 5]:
        result_seq, result_score = beam_search(
            fake_predict,
            start_token=BOS,
            eos_token=EOS,
            beam_size=beam_size,
            max_length=10,
        )
        result_text = " ".join(vocab[t] for t in result_seq)
        print(f"  Beam={beam_size}: {result_text} (score={result_score:.3f})")

    print("\n--- Done! ---")
