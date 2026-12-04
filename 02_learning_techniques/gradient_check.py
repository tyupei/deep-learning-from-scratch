import numpy as np
from dataset.mnist import load_mnist
from multi_layer_net import MultiLayerNet

# 6章で追加した BatchNormalization の逆伝播と Weight decay の勾配が正しいかを、
# 数値微分と比べて確認する。
# （Dropout は forward のたびにマスクがランダムに変わり数値微分と比べられないので外す）

np.random.seed(0)
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

network = MultiLayerNet(input_size=784, hidden_size_list=[10, 10], output_size=10,
                        weight_init_std='he', weight_decay_lambda=0.1,
                        use_batchnorm=True)

x_batch = x_train[:3]
t_batch = t_train[:3]

grad_numerical = network.numerical_gradient(x_batch, t_batch)
grad_backprop = network.gradient(x_batch, t_batch)

for key in grad_numerical.keys():
    diff = np.average(np.abs(grad_backprop[key] - grad_numerical[key]))
    print(f"{key:7s}: {diff:.2e}")
