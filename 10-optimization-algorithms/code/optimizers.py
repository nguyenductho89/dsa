"""
Module 10: Optimization Algorithms
Implement SGD, Momentum, Adam, AdamW from scratch
"""
import numpy as np


# === 1. SGD ===

class SGD:
    """Stochastic Gradient Descent"""

    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        """params -= lr * grads"""
        for p, g in zip(params, grads):
            p -= self.lr * g


# === 2. SGD with Momentum ===

class SGDMomentum:
    """SGD with Momentum - thêm quán tính"""

    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.velocities = None

    def step(self, params, grads):
        if self.velocities is None:
            self.velocities = [np.zeros_like(p) for p in params]

        for i, (p, g) in enumerate(zip(params, grads)):
            self.velocities[i] = self.momentum * self.velocities[i] + g
            p -= self.lr * self.velocities[i]


# === 3. Adam ===

class Adam:
    """Adam optimizer - Adaptive Moment Estimation"""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None  # first moment (mean)
        self.v = None  # second moment (variance)
        self.t = 0     # timestep

    def step(self, params, grads):
        self.t += 1

        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        for i, (p, g) in enumerate(zip(params, grads)):
            # Update biased first moment estimate
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g

            # Update biased second raw moment estimate
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g ** 2

            # Compute bias-corrected estimates
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            # Update parameters
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# === 4. AdamW ===

class AdamW:
    """AdamW = Adam + Decoupled Weight Decay (dùng trong LLM training)"""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8,
                 weight_decay=0.01):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        self.t += 1

        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

        for i, (p, g) in enumerate(zip(params, grads)):
            # Adam update (WITHOUT weight decay in gradient)
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            # Decoupled weight decay (SEPARATE from Adam)
            p -= self.lr * self.weight_decay * p


# === 5. Cosine Annealing with Warmup ===

def cosine_warmup_schedule(step, total_steps, warmup_steps, max_lr, min_lr=0):
    """Learning rate schedule: warmup → cosine decay"""
    if step < warmup_steps:
        # Linear warmup
        return max_lr * step / warmup_steps
    else:
        # Cosine decay
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * progress))


# === 6. Gradient Clipping ===

def clip_grad_norm(grads, max_norm=1.0):
    """Clip gradients by global norm"""
    total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        for g in grads:
            g *= scale
    return total_norm


# === DEMO: Optimize a simple function ===

if __name__ == "__main__":
    np.random.seed(42)
    print("=" * 50)
    print("Module 10: Optimization Algorithms Demo")
    print("=" * 50)

    # Minimize f(x, y) = (x - 3)² + (y + 2)²
    # Optimal: x=3, y=-2

    def loss_fn(params):
        x, y = params[0][0], params[1][0]
        return (x - 3) ** 2 + (y + 2) ** 2

    def grad_fn(params):
        x, y = params[0][0], params[1][0]
        return [np.array([2 * (x - 3)]), np.array([2 * (y + 2)])]

    optimizers = {
        "SGD (lr=0.1)": SGD(lr=0.1),
        "SGD+Momentum": SGDMomentum(lr=0.1, momentum=0.9),
        "Adam": Adam(lr=0.1),
        "AdamW": AdamW(lr=0.1, weight_decay=0.01),
    }

    for name, opt in optimizers.items():
        params = [np.array([0.0]), np.array([0.0])]  # Start at (0, 0)
        print(f"\n--- {name} ---")

        for step in range(50):
            grads = grad_fn(params)
            opt.step(params, grads)

            if step in [0, 9, 24, 49]:
                l = loss_fn(params)
                print(f"  Step {step+1:2d}: x={params[0][0]:7.4f}, "
                      f"y={params[1][0]:7.4f}, loss={l:.6f}")

    # Learning rate schedule demo
    print("\n--- Cosine Warmup Schedule ---")
    total_steps = 100
    warmup_steps = 10
    max_lr = 3e-4

    milestones = [0, 5, 10, 25, 50, 75, 100]
    for s in milestones:
        lr = cosine_warmup_schedule(s, total_steps, warmup_steps, max_lr)
        bar = "#" * int(lr / max_lr * 40)
        print(f"  Step {s:3d}: lr={lr:.6f} |{bar}")

    print("\n--- Done! ---")
