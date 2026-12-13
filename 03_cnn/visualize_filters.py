import os
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet


def plot_maps(maps, title, filename, ncols=10):
    """(枚数, 高さ, 幅) の配列を、格子状に並べて表示・保存する"""
    n = maps.shape[0]
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols, nrows + 0.6))
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i < n:
            ax.imshow(maps[i], cmap='gray', interpolation='nearest')
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(os.path.join('images', filename), dpi=150)
    plt.show()


os.makedirs('images', exist_ok=True)

# ---------------------------------------------------------------
# 学習前のフィルタ
# train.py と同じく seed(0) の直後にネットワークを作るので、
# 学習を始めたときとまったく同じ初期値になる
# ---------------------------------------------------------------
np.random.seed(0)
network = SimpleConvNet()
W_before = network.params['W1'].copy()   # このあと上書きするのでコピーしておく

# ---------------------------------------------------------------
# 学習後のパラメータを読み込む
# レイヤと params は同じ配列を共有しているので、[...] = で中身だけ書き換える
# （network.params[key] = ... とすると共有が切れて、レイヤ側は古い重みのままになる）
# ---------------------------------------------------------------
params = np.load('params.npz')
for key in network.params.keys():
    network.params[key][...] = params[key]
W_after = network.params['W1']

# W1: (30, 1, 5, 5) → チャネル 0 を取り出して (30, 5, 5)
plot_maps(W_before[:, 0], 'Conv1 filters (before training)', 'filters_before.png')
plot_maps(W_after[:, 0], 'Conv1 filters (after training)', 'filters_after.png')

# ---------------------------------------------------------------
# 特徴マップ：テスト画像1枚に 30 枚のフィルタをかけた出力
# ---------------------------------------------------------------
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)
x = x_test[:1]                                   # (1, 1, 28, 28)
feature = network.layers['Conv1'].forward(x)     # (1, 30, 24, 24)

plt.figure(figsize=(2, 2))
plt.imshow(x[0, 0], cmap='gray')
plt.title(f'input (label {t_test[0]})')
plt.axis('off')
plt.show()

plot_maps(feature[0], 'Conv1 feature maps', 'feature_maps.png')