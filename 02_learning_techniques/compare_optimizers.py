import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet
from optimizers import SGD, Momentum, AdaGrad, Adam

# ============================================================
# 実験1：関数 f(x, y) = x^2/20 + y^2 の最小値探索で、更新経路を比べる
#   x 方向にはなだらか、y 方向には急な「細長いお椀」。
#   SGD は y 方向にジグザグし、x 方向にはなかなか進まない。
# ============================================================

def f(x, y):
    return x ** 2 / 20.0 + y ** 2

def df(x, y):
    return x / 10.0, 2.0 * y

init_pos = (-7.0, 2.0)
optimizers_2d = {
    'SGD': SGD(lr=0.95),
    'Momentum': Momentum(lr=0.1),
    'AdaGrad': AdaGrad(lr=1.5),
    'Adam': Adam(lr=0.3),
}

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
X, Y = np.meshgrid(np.arange(-10, 10, 0.01), np.arange(-5, 5, 0.01))
Z = f(X, Y)
Z[Z > 7] = 0  # 等高線を見やすくするため

for ax, (name, optimizer) in zip(axes.flat, optimizers_2d.items()):
    params = {'x': np.array(init_pos[0]), 'y': np.array(init_pos[1])}
    grads = {}
    x_history, y_history = [], []

    for i in range(30):
        x_history.append(float(params['x']))
        y_history.append(float(params['y']))
        grads['x'], grads['y'] = df(params['x'], params['y'])
        optimizer.update(params, grads)

    ax.contour(X, Y, Z, levels=15, colors='gray', linewidths=0.5)
    ax.plot(x_history, y_history, 'o-', color='red', markersize=3)
    ax.plot(0, 0, '+', color='black', markersize=10)
    ax.set_xlim(-10, 10)
    ax.set_ylim(-5, 5)
    ax.set_title(name)
    ax.set_xlabel('x')
    ax.set_ylabel('y')

plt.tight_layout()
plt.savefig('images/optimizer_paths.png', dpi=120)
plt.show()


# ============================================================
# 実験2：MNIST で、5層ネットワークの学習の速さを比べる
# ============================================================
np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

train_size = x_train.shape[0]
batch_size = 128
max_iterations = 2000

optimizers = {
    'SGD': SGD(lr=0.01),
    'Momentum': Momentum(lr=0.01),
    'AdaGrad': AdaGrad(lr=0.01),
    'Adam': Adam(lr=0.001),
}

networks = {}
train_loss = {}
for key in optimizers.keys():
    networks[key] = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100],
                                  output_size=10, weight_init_std='he')
    train_loss[key] = []

for i in range(max_iterations):
    # すべての手法に同じミニバッチを与えて公平に比べる
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    for key in optimizers.keys():
        grads = networks[key].gradient(x_batch, t_batch)
        optimizers[key].update(networks[key].params, grads)
        loss = networks[key].loss(x_batch, t_batch)
        train_loss[key].append(loss)

    if i % 500 == 0:
        print(f"===== iteration {i} =====")
        for key in optimizers.keys():
            print(f"  {key:9s}: loss {train_loss[key][-1]:.4f}")

print("===== test accuracy =====")
for key in optimizers.keys():
    print(f"  {key:9s}: {networks[key].accuracy(x_test, t_test):.4f}")


def smooth(x, window=20):
    """損失はミニバッチごとにばらつくので、移動平均でならして表示する"""
    return np.convolve(x, np.ones(window) / window, mode='valid')


markers = {'SGD': 'o', 'Momentum': 'x', 'AdaGrad': 's', 'Adam': 'D'}
plt.figure(figsize=(7, 4.5))
for key in optimizers.keys():
    y = smooth(train_loss[key])
    plt.plot(np.arange(len(y)), y, marker=markers[key], markevery=200, label=key)
plt.xlabel('iteration')
plt.ylabel('loss (moving average)')
plt.ylim(0, 1)
plt.title('Optimizers on MNIST (5-layer, He init)')
plt.legend()
plt.tight_layout()
plt.savefig('images/optimizer_mnist.png', dpi=120)
plt.show()
