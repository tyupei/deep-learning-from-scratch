import os
import time
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from simple_convnet import SimpleConvNet
from optimizers import Adam

# True : 小さいデータで動作確認（数分）
# False: 全データで本番の学習（30分〜1時間ほど）
QUICK = False

np.random.seed(0)

# ---------------------------------------------------------------
# データの読み込み（CNN なので flatten=False で (N, 1, 28, 28) のまま）
# ---------------------------------------------------------------
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False, one_hot_label=True)

if QUICK:
    x_train, t_train = x_train[:5000], t_train[:5000]
    x_test, t_test = x_test[:1000], t_test[:1000]
    max_epochs = 5
else:
    max_epochs = 20

# ---------------------------------------------------------------
# ネットワークと最適化手法
# ---------------------------------------------------------------
network = SimpleConvNet(input_dim=(1, 28, 28),
                        conv_param={'filter_num': 30, 'filter_size': 5, 'pad': 0, 'stride': 1},
                        hidden_size=100, output_size=10, weight_init_std=0.01)
optimizer = Adam(lr=0.001)

train_size = x_train.shape[0]
batch_size = 100
iter_per_epoch = max(train_size // batch_size, 1)
max_iter = max_epochs * iter_per_epoch

# エポックごとの精度は時間短縮のため 1000 枚だけで評価する
eval_n = 1000
x_train_eval, t_train_eval = x_train[:eval_n], t_train[:eval_n]
x_test_eval, t_test_eval = x_test[:eval_n], t_test[:eval_n]

train_loss_list = []
train_acc_list = []
test_acc_list = []

# ---------------------------------------------------------------
# 学習ループ
# ---------------------------------------------------------------
start = time.time()
for i in range(max_iter):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.gradient(x_batch, t_batch)
    optimizer.update(network.params, grads)

    # gradient の中で forward 済みなので、SoftmaxWithLoss に保存された loss をそのまま使う
    train_loss_list.append(network.last_layer.loss)

    if (i + 1) % iter_per_epoch == 0:
        epoch = (i + 1) // iter_per_epoch
        train_acc = network.accuracy(x_train_eval, t_train_eval)
        test_acc = network.accuracy(x_test_eval, t_test_eval)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        elapsed = time.time() - start
        print(f"epoch {epoch:2d} | loss {network.last_layer.loss:.4f} | "
              f"train acc {train_acc:.4f} | test acc {test_acc:.4f} | {elapsed:.0f}s")

# ---------------------------------------------------------------
# 最終的なテスト精度（テストデータ全体）
# ---------------------------------------------------------------
final_test_acc = network.accuracy(x_test, t_test)
print(f"\nfinal test acc: {final_test_acc:.4f}  ({x_test.shape[0]} images)")

# ---------------------------------------------------------------
# パラメータの保存（.gitignore で *.npz は除外済み）
# ---------------------------------------------------------------
np.savez('params.npz', **network.params)
print("saved params.npz")

# ---------------------------------------------------------------
# 学習曲線の保存
# ---------------------------------------------------------------
os.makedirs('images', exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(train_loss_list, linewidth=0.5)
axes[0].set_xlabel('iteration')
axes[0].set_ylabel('loss')
axes[0].set_title('Training loss')

epochs = np.arange(1, len(train_acc_list) + 1)
axes[1].plot(epochs, train_acc_list, marker='o', label='train')
axes[1].plot(epochs, test_acc_list, marker='s', label='test')
axes[1].set_xlabel('epoch')
axes[1].set_ylabel('accuracy')
axes[1].set_ylim(0.9, 1.0)
axes[1].set_title('Accuracy')
axes[1].legend()

plt.tight_layout()
plt.savefig('images/training_curve.png', dpi=150)
plt.show()