import numpy as np
from functions import sigmoid, softmax, cross_entropy_error

# ---------------------------------------------------------------
# 01 から引き継いだレイヤ（Relu / Affine / SoftmaxWithLoss）
# ---------------------------------------------------------------

class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout
        return dx


class Sigmoid:
    """重みの初期値の実験（Xavier）で使う。y = 1/(1+exp(-x)), dy/dx = y(1-y)"""
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = sigmoid(x)
        self.out = out
        return out

    def backward(self, dout):
        dx = dout * self.out * (1.0 - self.out)
        return dx


class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        out = np.dot(x, self.W) + self.b
        return out

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)
        return dx


class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss

    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        dx = (self.y - self.t) / batch_size
        return dx


# ---------------------------------------------------------------
# 6章で追加したレイヤ（Dropout / BatchNormalization）
# ---------------------------------------------------------------

class Dropout:
    """学習時はニューロンを確率 dropout_ratio でランダムに消す。

    学習時 : y = x * mask        （mask は 0 か 1）
    推論時 : y = x * (1 - ratio) （学習時の「平均的な出力の大きさ」に合わせる）

    逆伝播は ReLU と同じ考え方で、forward で通した要素だけ勾配を通す。
    """
    def __init__(self, dropout_ratio=0.5):
        self.dropout_ratio = dropout_ratio
        self.mask = None

    def forward(self, x, train_flg=True):
        if train_flg:
            self.mask = np.random.rand(*x.shape) > self.dropout_ratio
            return x * self.mask
        else:
            return x * (1.0 - self.dropout_ratio)

    def backward(self, dout):
        return dout * self.mask


class BatchNormalization:
    """ミニバッチ内で各ニューロンの出力を平均0・分散1に正規化し、
    学習可能なパラメータ gamma（拡大）と beta（平行移動）で調整する。

        mu  = mean(x)                 （バッチ方向の平均、形は (D,)）
        var = mean((x - mu)^2)
        xn  = (x - mu) / sqrt(var + eps)
        y   = gamma * xn + beta

    推論時は、学習中に移動平均で記録しておいた running_mean / running_var を使う。
    入力は (N, D) の2次元を想定（全結合層の後ろに置く）。
    """
    def __init__(self, gamma, beta, momentum=0.9, running_mean=None, running_var=None):
        self.gamma = gamma
        self.beta = beta
        self.momentum = momentum

        # 推論時に使う平均と分散
        self.running_mean = running_mean
        self.running_var = running_var

        # 逆伝播で使う中間データ
        self.batch_size = None
        self.xc = None
        self.std = None
        self.xn = None
        self.dgamma = None
        self.dbeta = None

    def forward(self, x, train_flg=True):
        if self.running_mean is None:
            D = x.shape[1]
            self.running_mean = np.zeros(D)
            self.running_var = np.zeros(D)

        if train_flg:
            mu = x.mean(axis=0)
            xc = x - mu
            var = np.mean(xc ** 2, axis=0)
            std = np.sqrt(var + 1e-7)
            xn = xc / std

            self.batch_size = x.shape[0]
            self.xc = xc
            self.std = std
            self.xn = xn
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            xc = x - self.running_mean
            xn = xc / np.sqrt(self.running_var + 1e-7)

        out = self.gamma * xn + self.beta
        return out

    def backward(self, dout):
        # y = gamma * xn + beta  （gamma, beta はバッチで共有 → バッチ方向に和）
        self.dbeta = dout.sum(axis=0)
        self.dgamma = np.sum(self.xn * dout, axis=0)
        dxn = self.gamma * dout

        # xn = xc / std  （xc と std の両方の経路に勾配が流れる）
        dxc = dxn / self.std
        dstd = -np.sum((dxn * self.xc) / (self.std * self.std), axis=0)

        # std = sqrt(var + eps),  var = mean(xc^2)
        dvar = 0.5 * dstd / self.std
        dxc += (2.0 / self.batch_size) * self.xc * dvar

        # xc = x - mu,  mu = mean(x)
        dmu = np.sum(dxc, axis=0)
        dx = dxc - dmu / self.batch_size
        return dx
