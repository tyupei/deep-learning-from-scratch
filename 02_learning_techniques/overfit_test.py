import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from optimizers import SGD

# ============================================================
# 過学習とその抑制：
#   わざと過学習を起こす条件（訓練データ300枚 + 7層の大きなネットワーク）で、
#   (1) 何もしない  (2) Weight decay  (3) Dropout
#   の3つを比べる。訓練精度とテスト精度の「差」に注目する。
# ============================================================

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

x_train = x_train[:300]
t_train = t_train[:300]

max_epochs = 301
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.01
iter_per_epoch = max(train_size // batch_size, 1)

settings = {
    'No regularization':        dict(weight_decay_lambda=0,   use_dropout=False),
    'Weight decay (λ=0.1)':     dict(weight_decay_lambda=0.1, use_dropout=False),
    'Dropout (ratio=0.2)':      dict(weight_decay_lambda=0,   use_dropout=True, dropout_ratio=0.2),
}

results = {}
for name, kwargs in settings.items():
    np.random.seed(0)
    network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100, 100, 100],
                            output_size=10, **kwargs)
    optimizer = SGD(lr=learning_rate)

    train_acc_list, test_acc_list = [], []
    for i in range(max_epochs * iter_per_epoch):
        batch_mask = np.random.choice(train_size, batch_size)
        grads = network.gradient(x_train[batch_mask], t_train[batch_mask])
        optimizer.update(network.params, grads)

        if i % iter_per_epoch == 0:
            train_acc_list.append(network.accuracy(x_train, t_train))
            test_acc_list.append(network.accuracy(x_test, t_test))

    results[name] = (train_acc_list, test_acc_list)
    print(f"{name:22s} | train acc: {train_acc_list[-1]:.4f} | test acc: {test_acc_list[-1]:.4f}"
          f" | gap: {train_acc_list[-1] - test_acc_list[-1]:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (name, (train_acc, test_acc)) in zip(axes, results.items()):
    epochs = np.arange(len(train_acc))
    ax.plot(epochs, train_acc, label='train')
    ax.plot(epochs, test_acc, linestyle='--', label='test')
    ax.set_title(name)
    ax.set_xlabel('epoch')
    ax.set_ylabel('accuracy')
    ax.set_ylim(0, 1.0)
    ax.legend(loc='lower right')

plt.tight_layout()
plt.savefig('images/overfit.png', dpi=120)
plt.show()
