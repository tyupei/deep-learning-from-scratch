import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from optimizers import SGD, Momentum, AdaGrad, Adam

# ============================================================
# 本にない実験：学習率をどれだけ外しても学習できるか（学習率への頑健さ）
#
# compare_optimizers.py では「本に書いてある学習率」で比べたが、
# 実際には最適な学習率はわからない。そこで各手法について
# 学習率を 1e-5 〜 1 まで振って、一定回数学習した後のテスト精度を比べる。
# 「良い精度が出る学習率の幅」が広い手法ほど、調整が楽だと言える。
# ============================================================

np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

train_size = x_train.shape[0]
batch_size = 128
max_iterations = 1000
learning_rates = 10.0 ** np.arange(-5, 0.5, 0.5)   # 1e-5, 3e-5, ..., 1

optimizer_classes = {'SGD': SGD, 'Momentum': Momentum, 'AdaGrad': AdaGrad, 'Adam': Adam}

# 公平にするため、すべての条件で同じ初期重みと同じミニバッチの順番を使う
batch_masks = [np.random.choice(train_size, batch_size) for _ in range(max_iterations)]
init_seed = 1

results = {key: [] for key in optimizer_classes.keys()}

for name, OptimizerClass in optimizer_classes.items():
    for lr in learning_rates:
        np.random.seed(init_seed)
        network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100],
                                output_size=10, weight_init_std='he')
        optimizer = OptimizerClass(lr=lr)

        with np.errstate(all='ignore'):   # 学習率が大きすぎて発散したときの警告を抑える
            for i in range(max_iterations):
                x_batch = x_train[batch_masks[i]]
                t_batch = t_train[batch_masks[i]]
                grads = network.gradient(x_batch, t_batch)
                optimizer.update(network.params, grads)
            acc = network.accuracy(x_test, t_test)

        results[name].append(acc)
        print(f"{name:9s} lr={lr:.0e}  test acc = {acc:.4f}")

markers = {'SGD': 'o', 'Momentum': 'x', 'AdaGrad': 's', 'Adam': 'D'}
plt.figure(figsize=(7, 4.5))
for name in optimizer_classes.keys():
    plt.plot(learning_rates, results[name], marker=markers[name], label=name)
plt.xscale('log')
plt.xlabel('learning rate')
plt.ylabel(f'test accuracy after {max_iterations} iterations')
plt.ylim(0, 1)
plt.axhline(0.95, color='gray', linestyle=':', linewidth=1)
plt.title('Sensitivity to learning rate')
plt.legend(loc='lower left')
plt.tight_layout()
plt.savefig('images/lr_sensitivity.png', dpi=120)
plt.show()
