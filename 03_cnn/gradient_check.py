import numpy as np
from simple_convnet import SimpleConvNet

np.random.seed(0)
network = SimpleConvNet(input_dim=(1, 10, 10),
                        conv_param={'filter_num': 10, 'filter_size': 3, 'pad': 0, 'stride': 1},
                        hidden_size=10, output_size=10, weight_init_std=0.01)

x = np.random.rand(1, 1, 10, 10)
t = np.zeros((1, 10))
t[0, 1] = 1  

grad_num = network.numerical_gradient(x, t)
grad = network.gradient(x, t)

for key in grad_num.keys():
    diff = np.average(np.abs(grad[key] - grad_num[key]))
    print(f"{key}: {diff:.2e}")