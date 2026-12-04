import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from optimizers import SGD

# ============================================================
# ハイパーパラメータの最適化（ランダムサーチ）
#   学習率 lr と Weight decay の強さ λ を、対数スケールで一様にランダムに選び、
#   「検証データ」の精度で良し悪しを判断する。
#   テストデータは最終評価にだけ使い、ハイパーパラメータ選びには使わない。
# ============================================================

np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

# 速く終わるように訓練データを500枚に減らす
x_train = x_train[:500]
t_train = t_train[:500]

# 訓練データの20%を検証データとして切り出す（先にシャッフルしておく）
validation_rate = 0.20
validation_num = int(x_train.shape[0] * validation_rate)
perm = np.random.permutation(x_train.shape[0])
x_train, t_train = x_train[perm], t_train[perm]
x_val, t_val = x_train[:validation_num], t_train[:validation_num]
x_train, t_train = x_train[validation_num:], t_train[validation_num:]

max_epochs = 50
batch_size = 100


def train(lr, weight_decay):
    network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100, 100, 100],
                            output_size=10, weight_decay_lambda=weight_decay)
    optimizer = SGD(lr=lr)
    train_size = x_train.shape[0]
    iter_per_epoch = max(train_size // batch_size, 1)

    train_acc_list, val_acc_list = [], []
    for i in range(max_epochs * iter_per_epoch):
        batch_mask = np.random.choice(train_size, batch_size)
        grads = network.gradient(x_train[batch_mask], t_train[batch_mask])
        optimizer.update(network.params, grads)

        if i % iter_per_epoch == 0:
            train_acc_list.append(network.accuracy(x_train, t_train))
            val_acc_list.append(network.accuracy(x_val, t_val))

    return train_acc_list, val_acc_list


optimization_trial = 100
results_val = {}
results_train = {}
trials = []   # (lr, weight_decay, 最終の検証精度)

for trial in range(optimization_trial):
    # 探索範囲：10^-8 〜 10^-4（λ）、10^-6 〜 10^-2（lr）
    weight_decay = 10 ** np.random.uniform(-8, -4)
    lr = 10 ** np.random.uniform(-6, -2)

    train_acc_list, val_acc_list = train(lr, weight_decay)
    print(f"trial {trial + 1:3d} | val acc: {val_acc_list[-1]:.3f} | lr: {lr:.2e}, weight decay: {weight_decay:.2e}")
    key = f"lr:{lr:.2e}, wd:{weight_decay:.2e}"
    results_val[key] = val_acc_list
    results_train[key] = train_acc_list
    trials.append((lr, weight_decay, val_acc_list[-1]))

# ---- 図1：検証精度が高かった上位20件の学習曲線 ----
print("=========== Hyper-Parameter Optimization Result ===========")
graph_draw_num = 20
col_num = 5
row_num = int(np.ceil(graph_draw_num / col_num))

fig, axes = plt.subplots(row_num, col_num, figsize=(14, 9))
ranked = sorted(results_val.items(), key=lambda x: x[1][-1], reverse=True)
for i, (key, val_acc_list) in enumerate(ranked[:graph_draw_num]):
    print(f"Best-{i + 1:2d} (val acc: {val_acc_list[-1]:.3f}) | {key}")
    ax = axes.flat[i]
    x = np.arange(len(val_acc_list))
    ax.plot(x, val_acc_list, label='val')
    ax.plot(x, results_train[key], '--', label='train')
    ax.set_title(f"Best-{i + 1}\nlr={key.split(',')[0][3:]}", fontsize=9)
    ax.set_ylim(0.0, 1.0)
    if i % col_num != 0:
        ax.set_yticks([])
    if i < graph_draw_num - col_num:
        ax.set_xticks([])
    if i == 0:
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('images/hyperparameter_top20.png', dpi=120)
plt.show()

# ---- 図2：探索した (lr, λ) の散布図（色＝検証精度） ----
lrs, wds, accs = map(np.array, zip(*trials))
plt.figure(figsize=(7, 5))
sc = plt.scatter(lrs, wds, c=accs, cmap='viridis', vmin=0, vmax=1, s=40, edgecolors='k', linewidths=0.3)
plt.colorbar(sc, label='validation accuracy')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('learning rate')
plt.ylabel('weight decay λ')
plt.title('Random search of hyperparameters')
plt.tight_layout()
plt.savefig('images/hyperparameter_scatter.png', dpi=120)
plt.show()
