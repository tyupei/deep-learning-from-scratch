import numpy as np
import matplotlib.pyplot as plt
from functions import sigmoid
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from optimizers import SGD

# ============================================================
# 実験1：隠れ層のアクティベーション（活性化関数の出力）の分布を見る
#   1000個のランダムな入力を、5層（各100ニューロン）に通して、
#   各層の出力のヒストグラムを描く。重み以外は何も学習しない。
# ============================================================

def relu(x):
    return np.maximum(0, x)

def activation_histograms(activation, init_settings, filename):
    np.random.seed(0)
    x = np.random.randn(1000, 100)
    node_num = 100
    hidden_layer_size = 5

    fig, axes = plt.subplots(len(init_settings), hidden_layer_size,
                             figsize=(12, 2.4 * len(init_settings)))

    for row, (label, w_std) in enumerate(init_settings.items()):
        z = x
        for i in range(hidden_layer_size):
            w = np.random.randn(node_num, node_num) * w_std
            a = np.dot(z, w)
            z = activation(a)

            ax = axes[row, i]
            if activation is relu:
                # ReLU は負の入力がすべて 0 になり、0 の棒だけが極端に高くなるので、0 を除いて描く
                ax.hist(z[z > 0].flatten(), 30, range=(0, 3))
            else:
                ax.hist(z.flatten(), 30, range=(0, 1))
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f'layer {i + 1}')
            if i == 0:
                ax.set_ylabel(label, fontsize=10)

    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.show()


# sigmoid：std=1 だと 0 と 1 に偏り（勾配消失）、std=0.01 だと 0.5 に集中（表現力の制限）
activation_histograms(sigmoid,
                      {'std=1': 1.0, 'std=0.01': 0.01, 'Xavier': np.sqrt(1.0 / 100)},
                      'images/activation_hist_sigmoid.png')

# ReLU：Xavier だと層が深くなるほど分布が縮み、He だと各層で同じ広がりが保たれる
activation_histograms(relu,
                      {'std=0.01': 0.01, 'Xavier': np.sqrt(1.0 / 100), 'He': np.sqrt(2.0 / 100)},
                      'images/activation_hist_relu.png')


# ============================================================
# 実験2：MNIST で、重みの初期値による学習の違いを比べる
#   5層（各100ニューロン）、ReLU、SGD(lr=0.01)
# ============================================================
np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

train_size = x_train.shape[0]
batch_size = 128
max_iterations = 2000

weight_init_types = {'std=0.01': 0.01, 'Xavier': 'sigmoid', 'He': 'relu'}
optimizer = SGD(lr=0.01)

networks = {}
train_loss = {}
for key, weight_type in weight_init_types.items():
    networks[key] = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100],
                                  output_size=10, weight_init_std=weight_type)
    train_loss[key] = []

for i in range(max_iterations):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    for key in weight_init_types.keys():
        grads = networks[key].gradient(x_batch, t_batch)
        optimizer.update(networks[key].params, grads)
        loss = networks[key].loss(x_batch, t_batch)
        train_loss[key].append(loss)

    if i % 500 == 0:
        print(f"===== iteration {i} =====")
        for key in weight_init_types.keys():
            print(f"  {key:8s}: loss {train_loss[key][-1]:.4f}")

print("===== test accuracy =====")
for key in weight_init_types.keys():
    print(f"  {key:8s}: {networks[key].accuracy(x_test, t_test):.4f}")


def smooth(x, window=20):
    return np.convolve(x, np.ones(window) / window, mode='valid')


markers = {'std=0.01': 'o', 'Xavier': 's', 'He': 'D'}
plt.figure(figsize=(7, 4.5))
for key in weight_init_types.keys():
    y = smooth(train_loss[key])
    plt.plot(np.arange(len(y)), y, marker=markers[key], markevery=200, label=key)
plt.xlabel('iteration')
plt.ylabel('loss (moving average)')
plt.ylim(0, 2.5)
plt.title('Weight initialization on MNIST (5-layer, ReLU, SGD)')
plt.legend()
plt.tight_layout()
plt.savefig('images/weight_init_mnist.png', dpi=120)
plt.show()
