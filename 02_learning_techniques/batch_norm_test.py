import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from optimizers import SGD

# ============================================================
# Batch Normalization の効果：
#   重みの初期値の標準偏差を 1 〜 0.0001 まで16通りに変えて、
#   BatchNorm あり／なしで学習の進み方を比べる。
#   BatchNorm があると、初期値が悪くても学習が進む（初期値に頑健になる）。
# ============================================================

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

# 学習データを減らして、違いが出やすく・速く終わるようにする
x_train = x_train[:1000]
t_train = t_train[:1000]

max_epochs = 20
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.01
iter_per_epoch = max(train_size // batch_size, 1)


def train(weight_init_std, use_batchnorm, seed):
    np.random.seed(seed)
    network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100, 100],
                            output_size=10, weight_init_std=weight_init_std,
                            use_batchnorm=use_batchnorm)
    optimizer = SGD(lr=learning_rate)

    train_acc_list = []
    with np.errstate(all='ignore'):
        for i in range(max_epochs * iter_per_epoch + 1):
            batch_mask = np.random.choice(train_size, batch_size)
            grads = network.gradient(x_train[batch_mask], t_train[batch_mask])
            optimizer.update(network.params, grads)

            if i % iter_per_epoch == 0:
                train_acc_list.append(network.accuracy(x_train, t_train))

    return train_acc_list


weight_scale_list = np.logspace(0, -4, num=16)
epochs = np.arange(max_epochs + 1)

fig, axes = plt.subplots(4, 4, figsize=(12, 10))
for i, w in enumerate(weight_scale_list):
    print(f"============== {i + 1}/16  w = {w:.4g} ==============")
    bn_acc = train(w, use_batchnorm=True, seed=i)
    plain_acc = train(w, use_batchnorm=False, seed=i)
    print(f"  final train acc  BatchNorm: {bn_acc[-1]:.3f}   Normal: {plain_acc[-1]:.3f}")

    ax = axes.flat[i]
    ax.plot(epochs, bn_acc, label='Batch Normalization', color='C0')
    ax.plot(epochs, plain_acc, linestyle='--', label='Normal (without BN)', color='C1')
    ax.set_title(f'W std = {w:.4g}', fontsize=10)
    ax.set_ylim(0, 1.0)
    if i % 4 != 0:
        ax.set_yticks([])
    else:
        ax.set_ylabel('train accuracy')
    if i < 12:
        ax.set_xticks([])
    else:
        ax.set_xlabel('epoch')
    if i == 15:
        ax.legend(loc='lower right', fontsize=8)

plt.tight_layout()
plt.savefig('images/batch_norm.png', dpi=120)
plt.show()
