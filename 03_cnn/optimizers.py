import numpy as np

# すべての最適化手法は update(params, grads) という同じ形をもつ。
# params の配列はレイヤ側（Affine の W など）と共有しているので、
# 更新は必ず -= や += で「その場で」書き換える（01 の README を参照）。


class SGD:
    """W ← W - lr * dL/dW"""
    def __init__(self, lr=0.01):
        self.lr = lr

    def update(self, params, grads):
        for key in params.keys():
            params[key] -= self.lr * grads[key]


class Momentum:
    """v ← momentum * v - lr * dL/dW
       W ← W + v
    「速度」v をもたせ、同じ向きの勾配が続くと加速、向きが振動すると打ち消し合う。
    """
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.v = None

    def update(self, params, grads):
        if self.v is None:
            self.v = {key: np.zeros_like(val) for key, val in params.items()}

        for key in params.keys():
            self.v[key] = self.momentum * self.v[key] - self.lr * grads[key]
            params[key] += self.v[key]


class AdaGrad:
    """h ← h + (dL/dW)^2          （要素ごとの2乗和を蓄積）
       W ← W - lr * dL/dW / sqrt(h)
    よく動いたパラメータほど学習率が小さくなる（要素ごとに学習率を調整）。
    """
    def __init__(self, lr=0.01):
        self.lr = lr
        self.h = None

    def update(self, params, grads):
        if self.h is None:
            self.h = {key: np.zeros_like(val) for key, val in params.items()}

        for key in params.keys():
            self.h[key] += grads[key] * grads[key]
            params[key] -= self.lr * grads[key] / (np.sqrt(self.h[key]) + 1e-7)


class Adam:
    """Momentum（1次モーメント m）と AdaGrad 系（2次モーメント v）の組み合わせ。

        m ← beta1 * m + (1 - beta1) * g
        v ← beta2 * v + (1 - beta2) * g^2
        m_hat = m / (1 - beta1^t),  v_hat = v / (1 - beta2^t)   （初期値0による偏りの補正）
        W ← W - lr * m_hat / (sqrt(v_hat) + eps)
    """
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.t = 0
        self.m = None
        self.v = None

    def update(self, params, grads):
        if self.m is None:
            self.m = {key: np.zeros_like(val) for key, val in params.items()}
            self.v = {key: np.zeros_like(val) for key, val in params.items()}

        self.t += 1
        for key in params.keys():
            g = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (g * g)

            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)

            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-7)
