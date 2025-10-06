from tensor import Tensor
import numpy as np
from nn.nn import Module

class SGD(Module):
    """
    Stochastic Gradient Descent optimizer.
    """
    def __init__(self, parameters, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__()
        self.parameters = list(parameters)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        # intialize momentum buffers for each parameter
        self._velocity = [np.zeros_like(param.data) for param in self.parameters]


    def step(self):
        for i, param in enumerate(self.parameters):
            if getattr(param, 'grad', None) is not None:
                grad = param.grad
                if self.weight_decay != 0:
                    grad = grad + self.weight_decay*param.data
                # update velocity for momentum
                self._velocity[i] = self.momentum*self._velocity[i] + grad
                param.data -= self.lr*self._velocity[i]
    
    def zero_grad(self):
        for param in self.parameters:
            if getattr(param, 'requires_grad', False):
                param.grad = np.zeros_like(param.data)

class AdaGrad(Module):
    """
    Adaptive Gradient Algorithm Optimizer.
    """
    def __init__(self, parameters, lr=0.01, eps=1e-8, weight_decay=0.0):
        super().__init__()
        self.parameters = list(parameters)
        self.lr = lr
        self.eps = eps
        self.weight_decay = weight_decay
        # initialize sum of squared gradients for each parameter
        self._sum_squared_grads = [np.zeros_like(param.data) for param in self.parameters]

    def step(self):
        for i, param in enumerate(self.parameters):
            if getattr(param, 'grad', None) is not None:
                grad = param.grad
                if self.weight_decay != 0:
                    grad = grad + self.weight_decay*param.data
                # accumulate squared gradients
                self._sum_squared_grads[i] += grad**2
                # update parameter
                adjusted_lr = self.lr / (np.sqrt(self._sum_squared_grads[i]) + self.eps)
                param.data -= adjusted_lr * grad
    
    def zero_grad(self):
        for param in self.parameters:
            if getattr(param, 'requires_grad', False):
                param.grad = np.zeros_like(param.data)

class RMSProp(Module):
    """
    Root Mean Square Propagation Optimizer.
    """
    def __init__(self, parameters, lr=0.01, beta=0.9, eps=1e-8, weight_decay=0.0):
        super().__init__()
        self.parameters = list(parameters)
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self.weight_decay = weight_decay
        # initialize moving average of squared gradients for each parameter
        self._avg_squared_grads = [np.zeros_like(param.data) for param in self.parameters]
    
    def step(self):
        for i, param in enumerate(self.parameters):
            if getattr(param, 'grad', None) is not None:
                grad = param.grad
                if self.weight_decay != 0:
                    grad = grad + self.weight_decay*param.data
                # update moving average of squared gradients
                self._avg_squared_grads[i] = self.beta*self._avg_squared_grads[i] + (1-self.beta)*grad**2
                # update parameter
                adjusted_lr = self.lr / (np.sqrt(self._avg_squared_grads[i]) + self.eps)
                param.data -= adjusted_lr * grad
    def zero_grad(self):
        for param in self.parameters:
            if getattr(param, 'requires_grad', False):
                param.grad = np.zeros_like(param.data)

class Adam(Module):
    """
    Adaptive Moment Estimation Optimizer.
    """
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__()
        self.parameters = list(parameters)
        self.lr = lr
        self.beta1 = betas[0]
        self.beta2 = betas[1]
        self.eps = eps
        self.weight_decay = weight_decay
        # initialize first and second moment estimates for each parameter
        self._m = [np.zeros_like(param.data) for param in self.parameters]
        self._v = [np.zeros_like(param.data) for param in self.parameters]
        self._t = 0  # time step

    def step(self):
        self._t += 1
        for i, param in enumerate(self.parameters):
            if getattr(param, 'grad', None) is not None:
                grad = param.grad
                if self.weight_decay != 0:
                    grad = grad + self.weight_decay*param.data
                # update biased first moment estimate
                self._m[i] = self.beta1*self._m[i] + (1-self.beta1)*grad
                # update biased second moment estimate
                self._v[i] = self.beta2*self._v[i] + (1-self.beta2)*(grad**2)
                # compute bias-corrected first moment estimate
                m_hat = self._m[i] / (1 - self.beta1**self._t)
                # compute bias-corrected second moment estimate
                v_hat = self._v[i] / (1 - self.beta2**self._t)
                # update parameter
                param.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
    
    def zero_grad(self):
        for param in self.parameters:
            if getattr(param, 'requires_grad', False):
                param.grad = np.zeros_like(param.data)

class StepLR:
    """
    Step Learning Rate Scheduler.
    """
    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.last_epoch = 0

    def step(self):
        self.last_epoch += 1
        if self.last_epoch % self.step_size == 0:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.gamma

def clip_grad_norm(parameters, max_norm):
    total_norm = 0
    for param in parameters:
        param_norm = np.linalg.norm(param.grad)
        total_norm += param_norm ** 2
    total_norm = np.sqrt(total_norm)
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for param in parameters:
            param.grad *= clip_coef