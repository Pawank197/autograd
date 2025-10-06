from tensor import Tensor
import numpy as np
import nn.activations as activations
from utils.helper import unbroadcast

"""
This module provides classes for forming neural network layers
"""

class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}

    def add_module(self, name: str, module: "Module"):
        if not isinstance(module, Module):
            raise TypeError(f'Expected a Module, got {type(module).__name__}')
        self._modules[name] = module
        object.__setattr__(self, name, module)

    def add_parameter(self, name: str, param: Tensor):
        if not isinstance(param, Tensor):
            raise TypeError(f"Expected a Tensor, got {type(param).__name__}")
        self._parameters[name] = param
        object.__setattr__(self, name, param)

    def parameters(self):
        for param in self._parameters.values():
            yield param
        for module in self._modules.values():
            yield from module.parameters()

    def zero_grad(self):
        for param in self.parameters():
            if getattr(param, 'requires_grad', False):
                param.grad = np.zeros_like(param.data)

    def train(self):
        """Set the module and all submodules to training mode."""
        self.training = True
        for module in self._modules.values():
            module.train()

    def eval(self):
        """Set the module and all submodules to evaluation mode. Also stops gradient calculation"""
        self.training = False
        for module in self._modules.values():
            module.eval()
            for param in module.parameters():
                param.requires_grad = False
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
class Sequential(Module):
    """
    A sequential container to hold multiple layers.
    Args:
        *layers: Variable number of layers to be added to the sequential container.
    """
    def __init__(self, *layers):
        super().__init__()
        for i, layer in enumerate(layers):
            if not isinstance(layer, Module):
                raise TypeError(f"EXpected a Module, got {type(layer).__name__}")
            self.add_module(f'layer_{i}', layer)
    
    def forward(self, x):
        for layer in self._modules.values():
            x = layer(x)
        return x
    
# layers

class Linear(Module):
    """
    A linear layer that applies a linear tranformation to the inputs.
    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
    Outputs:
        Tensor: Output tensor after applying the linear transformation. (*, in_features) -> (*, out_features)
    """
    def __init__(self, in_features, out_features, requires_grad=True):
        super().__init__()
        # Xavier uniform initialization range
        limit = np.sqrt(6.0 / (in_features + out_features))
        w_data = np.random.uniform(-limit, limit, (out_features, in_features)).astype(np.float32)
        b_data = np.zeros((out_features,), dtype=np.float32)

        w = Tensor(w_data, requires_grad=requires_grad, label=f'Linear weight')
        b = Tensor(b_data, requires_grad=requires_grad, label=f'linear bias')

        self.add_parameter('weight', w)
        self.add_parameter('bias', b)

    def forward(self, x):
        return x @ self.weight.T + self.bias

    
class Dropout(Module):
    """
    A dropout layer that randomly sets a fraction of input units to zero during training.
    Args:
        p (float): Probability of an element to be zeroed. Default is 0.5.
    """
    def __init__(self, p=0.5):
        super().__init__()
        if not (0 <= p < 1):
            raise ValueError("Dropout probability must be in the range [0, 1).")
        self.p = p
        self.training = True

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            # Generate mask and scale it
            mask = (np.random.rand(*x.data.shape) >= self.p).astype(x.data.dtype) / (1 - self.p)
            out = Tensor(x.data * mask, (x,), 'dropout')
            # Define backward pass
            def _backward():
                if x.requires_grad:
                    x.grad += unbroadcast(out.grad * mask, x.shape)
            out._backward = _backward
            return out
        return x
    
class LayerNorm(Module):
    """
    Layer Normalization layer.
    Args:
        normalized_shape (int or tuple): Shape of the features to normalize (e.g., number of features in the layer).
        eps (float): A small value to prevent division by zero. Default is 1e-5.
    """
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape
        self.eps = eps
        # Learnable parameters: gamma (scale) and beta (shift)
        self.gamma = Tensor(np.ones(normalized_shape), requires_grad=True)
        self.beta = Tensor(np.zeros(normalized_shape), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        # Compute mean and variance along the last dimension
        mean = x.data.mean(axis=-1, keepdims=True)
        var = x.data.var(axis=-1, keepdims=True)
        # Normalize the input
        x_normalized = (x.data - mean) / np.sqrt(var + self.eps)
        # Scale and shift
        out = self.gamma.data * x_normalized + self.beta.data
        # Wrap the result in a Tensor
        out_tensor = Tensor(out, (x, self.gamma, self.beta), 'layernorm')
        
        # Define backward pass
        def _backward():
            if x.requires_grad:
                N = x.data.shape[-1]
                x_mu = x.data - mean
                std_inv = 1.0 / np.sqrt(var + self.eps)

                dx_normalized = out_tensor.grad * self.gamma.data
                dvar = np.sum(dx_normalized * x_mu * -0.5 * std_inv**3, axis=-1, keepdims=True)
                dmean = np.sum(dx_normalized * -std_inv, axis=-1, keepdims=True) + dvar * np.mean(-2.0 * x_mu, axis=-1, keepdims=True)

                x.grad += unbroadcast((dx_normalized * std_inv) + (dvar * 2 * x_mu / N) + (dmean / N), x.shape)
            if self.gamma.requires_grad:
                self.gamma.grad += unbroadcast(np.sum(out_tensor.grad * x_normalized, axis=0), self.gamma.shape)
            if self.beta.requires_grad:
                self.beta.grad += unbroadcast(np.sum(out_tensor.grad, axis=0), self.beta.shape)

        out_tensor._backward = _backward
        return out_tensor
    

# Activation functions
class ReLU(Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: Tensor) -> Tensor:
        return activations.relu(x)
    
def Sigmoid(Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: Tensor) -> Tensor:
        return activations.sigmoid(x)

class Softmax(Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: Tensor) -> Tensor:
        return activations.softmax(x)
    
# 
    

