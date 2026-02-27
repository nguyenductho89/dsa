"""
Module 04: Graphs & Computational Graphs
Implement mini autograd engine (like micrograd)
"""
import numpy as np


class Value:
    """
    A node in the computational graph.
    Inspired by Andrej Karpathy's micrograd.
    """

    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value({self.label}={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        out = Value(self.data ** other, (self,), f'**{other}')

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * (other ** -1)

    def relu(self):
        out = Value(max(0, self.data), (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        """Reverse-mode autodiff (backpropagation)"""
        # Topological sort
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # Set gradient of output to 1
        self.grad = 1.0

        # Backpropagate in reverse topological order
        for node in reversed(topo):
            node._backward()


# === DEMO ===

if __name__ == "__main__":
    print("=" * 50)
    print("Module 04: Computational Graph (Mini Autograd)")
    print("=" * 50)

    # Example: y = (2x + 3)² where x = 1.5
    print("\n--- Example: y = (2x + 3)² ---")
    x = Value(1.5, label='x')
    w = Value(2.0, label='w')
    b = Value(3.0, label='b')

    # Forward pass (builds graph automatically)
    z = w * x + b       # z = 2(1.5) + 3 = 6
    y = z ** 2           # y = 6² = 36

    print(f"  x = {x.data}")
    print(f"  z = wx + b = {z.data}")
    print(f"  y = z² = {y.data}")

    # Backward pass
    y.backward()
    print(f"\n  Gradients:")
    print(f"  dy/dx = {x.grad}")  # dy/dx = 2w·z = 2(2)(6) = 24? No: dy/dz·dz/dx = 2z·w = 12·2 = 24
    print(f"  dy/dw = {w.grad}")  # dy/dw = 2z·x = 12·1.5 = 18
    print(f"  dy/db = {b.grad}")  # dy/db = 2z·1 = 12

    # Verify with calculus: y = (2x+3)²
    # dy/dx = 2(2x+3)·2 = 4(2·1.5+3) = 4·6 = 24 ✓
    # dy/dw = 2(wx+b)·x = 2·6·1.5 = 18 ✓
    # dy/db = 2(wx+b)·1 = 2·6 = 12 ✓

    # Example 2: Simple neural network forward pass
    print("\n--- Example: Simple Neuron ---")
    x1 = Value(2.0, label='x1')
    x2 = Value(0.5, label='x2')
    w1 = Value(-3.0, label='w1')
    w2 = Value(1.0, label='w2')
    bias = Value(6.0, label='bias')

    # Forward: y = relu(w1*x1 + w2*x2 + bias)
    z = w1 * x1 + w2 * x2 + bias  # -6 + 0.5 + 6 = 0.5
    y = z.relu()                    # relu(0.5) = 0.5

    # Loss = (y - target)²
    target = Value(1.0, label='target')
    loss = (y - target) ** 2        # (0.5 - 1)² = 0.25

    print(f"  z = {z.data:.4f}")
    print(f"  y = relu(z) = {y.data:.4f}")
    print(f"  loss = (y - target)² = {loss.data:.4f}")

    loss.backward()
    print(f"\n  Gradients:")
    print(f"  dloss/dw1 = {w1.grad:.4f}")
    print(f"  dloss/dw2 = {w2.grad:.4f}")
    print(f"  dloss/dbias = {bias.grad:.4f}")

    print("\n--- Done! ---")
