import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical
import math

def one_hot_max(x, axis=-1):
  """Compute one-hot vectors setting to one the index with the maximum value."""
  idx = torch.argmax(x, dim=axis)
  return F.one_hot(idx, num_classes=x.size(axis)).float()

def softmax(x, axis=-1):
  """Compute softmax values."""
  return F.softmax(x, dim=axis)

def softmax_sample(x):
  """Sample the categorical distribution from logits."""
  dist = OneHotCategorical(logits=x)
  return dist.sample()

# The CellEnsemble is now a torch.nn.Module to handle internal state (buffers)
class CellEnsemble(nn.Module):
  """Abstract parent class for place and head direction cell ensembles."""

  def __init__(self, n_cells, soft_targets, soft_init):
    super(CellEnsemble, self).__init__()
    self.n_cells = n_cells
    if soft_targets not in ["softmax", "voronoi", "sample", "normalized"]:
      raise ValueError
    else:
      self.soft_targets = soft_targets
    
    if soft_init is None:
      self.soft_init = soft_targets
    else:
      if soft_init not in [
          "softmax", "voronoi", "sample", "normalized", "zeros"
      ]:
        raise ValueError
      else:
        self.soft_init = soft_init

  def unnor_logpdf(self, trajs):
    """Abstract method: Calculates unnormalized log PDF."""
    raise NotImplementedError

  def get_unnor_logpdf(self, trajs):
    return self.unnor_logpdf(trajs)

  def get_targets(self, trajs):
    unnor_logp = self.unnor_logpdf(trajs)
    if self.soft_targets == "voronoi":
      return one_hot_max(unnor_logp, axis=-1)
    elif self.soft_targets == "softmax":
      return softmax(unnor_logp, axis=-1)
    elif self.soft_targets == "sample":
      return softmax_sample(unnor_logp)
    elif self.soft_targets == "normalized":
      # Normalized targets (Softmax approximation)
      return (torch.exp(unnor_logp) /
              (torch.exp(unnor_logp).sum(dim=-1, keepdim=True) + 1e-6))
    else:
      raise ValueError

  def get_init(self, init_conds):
    unnor_logp = self.unnor_logpdf(init_conds)
    if self.soft_init == "voronoi":
      return one_hot_max(unnor_logp, axis=-1)
    elif self.soft_init == "softmax":
      return softmax(unnor_logp, axis=-1)
    elif self.soft_init == "sample":
      return softmax_sample(unnor_logp)
    elif self.soft_init == "normalized":
      return (torch.exp(unnor_logp) /
              (torch.exp(unnor_logp).sum(dim=-1, keepdim=True) + 1e-6))
    elif self.soft_init == "zeros":
      return torch.zeros_like(unnor_logp)
    else:
      raise ValueError

  def loss(self, predictions, targets):
    """Loss (using the equivalent of tf.nn.sigmoid_cross_entropy_with_logits 
       or tf.nn.softmax_cross_entropy_with_logits_v2)."""
    
    # targets and predictions shape: [B, T, N]

    if self.soft_targets == "normalized":
      # (using BCELossWithLogits, equivalent to sigmoid cross-entropy)
      smoothing = 1e-2
      labels = (1. - smoothing) * targets + smoothing * 0.5
      
      # F.binary_cross_entropy_with_logits expects logits as input
      # The resulting loss is [B, T, N]
      loss = F.binary_cross_entropy_with_logits(
          predictions, labels, reduction='none')
      
      # Final reduction over all dimensions (B, T, N)
      return torch.mean(loss)
      
    else:
      # Replicates tf.nn.softmax_cross_entropy_with_logits_v2 using KLDivLoss 
      # for soft targets ("softmax", "voronoi", "sample").
      
      # 1. Apply log_softmax to predictions (logits)
      log_probs = F.log_softmax(predictions, dim=-1)
      
      # 2. Use KLDivLoss: F.kl_div(log_probs, targets)
      # Use reduction='none' for manual averaging.
      element_wise_loss = F.kl_div(log_probs, targets, reduction='none')
      
      # 3. Sum over the feature dimension (N) to get the loss per time step [B, T]
      loss = torch.sum(element_wise_loss, dim=-1) 

      # 4. Return the mean over the batch and time dimensions (B, T)
      return torch.mean(loss)


class PlaceCellEnsemble(CellEnsemble):
  """Calculates the dist over place cells given an absolute position."""

  def __init__(self, n_cells, stdev=0.35, pos_min=-5, pos_max=5, seed=None,
               soft_targets=None, soft_init=None):
    super(PlaceCellEnsemble, self).__init__(n_cells, soft_targets, soft_init)
    
    # Create a random MoG with fixed cov over the position (Nx2)
    rs = np.random.RandomState(seed)
    means = rs.uniform(pos_min, pos_max, size=(self.n_cells, 2))
    variances = np.ones_like(means) * stdev**2
    
    # Register as buffers in PyTorch Module
    self.register_buffer('means', torch.from_numpy(means).float())
    self.register_buffer('variances', torch.from_numpy(variances).float())

  def unnor_logpdf(self, trajs):
    # trajs shape: [B, T, 2]
    # self.means shape: [N, 2]
    # Output shape: [B, T, N]
    
    # Unsqueeze to align: [B, T, 1, 2] - [1, 1, N, 2] -> [B, T, N, 2]
    diff = trajs.unsqueeze(-2) - self.means.unsqueeze(0).unsqueeze(0)
    # (-0.5 * sum of (diff^2 / variances)) over the coordinate dimension (last dim)
    unnor_logp = -0.5 * torch.sum((diff**2) / self.variances, dim=-1)
    return unnor_logp


class HeadDirectionCellEnsemble(CellEnsemble):
  """Calculates the dist over HD cells given an absolute angle."""

  def __init__(self, n_cells, concentration=20, seed=None,
               soft_targets=None, soft_init=None):
    super(HeadDirectionCellEnsemble, self).__init__(n_cells,
                                                    soft_targets,
                                                    soft_init)
    # Create a random Von Mises with fixed cov over the position
    rs = np.random.RandomState(seed)
    means = rs.uniform(-np.pi, np.pi, size=(self.n_cells, 1))
    
    self.concentration = concentration
    # Register as buffer
    self.register_buffer('means', torch.from_numpy(means).float())

  def unnor_logpdf(self, trajs):
    # trajs shape: [B, T, 1]
    # self.means shape: [N, 1]
    # Output shape: [B, T, N]
    
    # Unsqueeze to align: [B, T, 1, 1] - [1, 1, N, 1] -> [B, T, N, 1]
    angle_diff = trajs.unsqueeze(-2) - self.means.unsqueeze(0).unsqueeze(0)
    
    # Compute wrapped difference using atan2
    angle_diff_wrapped = torch.atan2(
        torch.sin(angle_diff),
        torch.cos(angle_diff))
        
    # Remove the last dimension (size 1) and calculate unnormalized log-pdf
    # unnor_logp = concentration * cos(angle_diff)
    unnor_logp = self.concentration * torch.cos(angle_diff_wrapped.squeeze(-1))
    return unnor_logp