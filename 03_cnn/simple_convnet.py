import numpy as np
from collections import OrderedDict
from functions import numerical_gradient
from layers import Convolution, Pooling, Affine, Relu, SoftmaxWithLoss


class SimpleConvNet:
    """単純な CNN

    Conv1 → Relu1 → Pool1 → Affine1 → Relu2 → Affine2 → SoftmaxWithLoss

    形の変化（MNIST、デフォルト設定の場合）:
        入力    (N, 1, 28, 28)
        Conv1   (N, 30, 24, 24)   W1: (30, 1, 5, 5)
        Pool1   (N, 30, 12, 12)
        Affine1 (N, 100)          W2: (4320, 100)
        Affine2 (N, 10)           W3: (100, 10)
    """
    def __init__(self, input_dim=(1, 28, 28),
                 conv_param={'filter_num': 30, 'filter_size': 5, 'pad': 0, 'stride': 1},
                 hidden_size=100, output_size=10, weight_init_std=0.01):
        filter_num = conv_param['filter_num']
        filter_size = conv_param['filter_size']
        filter_pad = conv_param['pad']
        filter_stride = conv_param['stride']
        input_size = input_dim[1]

        # Conv の出力サイズ: (28 + 2*0 - 5) / 1 + 1 = 24
        conv_output_size = (input_size + 2*filter_pad - filter_size) // filter_stride + 1
        # 2×2 プーリングで縦横が半分になり、それが filter_num チャネル: 30 * 12 * 12 = 4320
        pool_output_size = filter_num * (conv_output_size // 2) * (conv_output_size // 2)

        # 重みの初期化
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.randn(filter_num, input_dim[0],
                                                              filter_size, filter_size)
        self.params['b1'] = np.zeros(filter_num)
        self.params['W2'] = weight_init_std * np.random.randn(pool_output_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)
        self.params['W3'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)

        # レイヤの生成（params と同じ配列を共有する）
        self.layers = OrderedDict()
        self.layers['Conv1'] = Convolution(self.params['W1'], self.params['b1'],
                                           filter_stride, filter_pad)
        self.layers['Relu1'] = Relu()
        self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2)
        self.layers['Affine1'] = Affine(self.params['W2'], self.params['b2'])
        self.layers['Relu2'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W3'], self.params['b3'])
        self.last_layer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x, t, batch_size=100):
        """CNN は一度に全データを通すとメモリを大量に使うので、batch_size 枚ずつ計算する。"""
        if t.ndim != 1:
            t = np.argmax(t, axis=1)

        acc = 0.0
        for i in range(0, x.shape[0], batch_size):
            tx = x[i:i+batch_size]
            tt = t[i:i+batch_size]
            y = self.predict(tx)
            y = np.argmax(y, axis=1)
            acc += np.sum(y == tt)

        return acc / x.shape[0]

    def numerical_gradient(self, x, t):
        """勾配確認用（とても遅いので、ごく少ないデータでだけ使う）"""
        loss_w = lambda w: self.loss(x, t)

        grads = {}
        for key in self.params.keys():
            grads[key] = numerical_gradient(loss_w, self.params[key])
        return grads

    def gradient(self, x, t):
        # forward
        self.loss(x, t)

        # backward
        dout = 1
        dout = self.last_layer.backward(dout)
        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)

        # 各レイヤに保存された勾配を集める
        grads = {}
        grads['W1'], grads['b1'] = self.layers['Conv1'].dW, self.layers['Conv1'].db
        grads['W2'], grads['b2'] = self.layers['Affine1'].dW, self.layers['Affine1'].db
        grads['W3'], grads['b3'] = self.layers['Affine2'].dW, self.layers['Affine2'].db
        return grads