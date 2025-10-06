from tensor import Tensor
import numpy as np
from utils.helper import unbroadcast
import nn.activations as activations

def MSELoss(y_pred: Tensor, y_true: Tensor) -> Tensor:
    """
    Computes the mean squared error (MSE) between predicted and true values:
    MSE = mean((y_true - y_pred)²), averaged over all elements.
    Make sure both y_true and y_pred are of the same shape.
    Args:
        y_true (Tensor): Shape (*)
        y_pred (Tensor): Shape (*)
    Returns:
        Tensor: Scalar loss
    """
    diff = y_true - y_pred                      # shape (B, C)
    mse = (diff ** 2).sum() / diff.data.size    # scalar
    mse.requires_grad = True

    def _backward():
        if y_pred.requires_grad:
            y_pred.grad += unbroadcast((-2 * diff.data / diff.data.size) * mse.grad, y_pred.shape)
    mse._backward = _backward
    return mse

def CrossEntropy(logits: Tensor, target) -> Tensor:
    """
    Cross-entropy loss for multi-class classification.
    logits: (N, C) Tensor
    target: (N,) numpy int64 array of class indices
    """
    N, C = logits.shape
    if target.shape[0] != N:
        raise ValueError("target must have shape (N,)")

    # stability
    logits_max = logits.max(axis=1, keepdims=True)
    shifted_logits = logits - logits_max

    log_sum_exp = shifted_logits.exp().sum(axis=1, keepdims=True).log()
    log_probs = shifted_logits - log_sum_exp  # (N, C)

    # one-hot encoding of targets
    target_one_hot = np.zeros((N, C), dtype=np.float32)
    target_one_hot[np.arange(N), target] = 1.0
    target_one_hot = Tensor(target_one_hot, requires_grad=False)

    loss = -(target_one_hot * log_probs).sum(axis=1).mean()
    return loss

def NLLLoss(log_probs: Tensor, target) -> Tensor:
    """
    Negative log-likelihood loss for multi-class classification.
    log_probs: (N, C) Tensor of log-probabilities (e.g., from log-softmax)
    target: (N,) numpy int64 array of class indices
    """
    N, C = log_probs.shape
    if target.shape[0] != N:
        raise ValueError("target must have shape (N,)")

    # one-hot encoding of targets
    target_one_hot = np.zeros((N, C), dtype=np.float32)
    target_one_hot[np.arange(N), target] = 1.0
    target_one_hot = Tensor(target_one_hot, requires_grad=False)

    loss = -(target_one_hot * log_probs).sum(axis=1).mean()
    return loss