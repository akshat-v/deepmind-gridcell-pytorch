import os
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import ensembles_pytorch as ensembles 
import scores 

np.seterr(invalid="ignore")

# --- Ensemble Creation Functions ---

def get_place_cell_ensembles(
    env_size, neurons_seed, targets_type, lstm_init_type, n_pc, pc_scale):
  """Create the ensembles for the Place cells."""
  place_cell_ensembles = [
      ensembles.PlaceCellEnsemble(
          n,
          stdev=s,
          pos_min=-env_size / 2.0,
          pos_max=env_size / 2.0,
          seed=neurons_seed,
          soft_targets=targets_type,
          soft_init=lstm_init_type)
      for n, s in zip(n_pc, pc_scale)
  ]
  return place_cell_ensembles


def get_head_direction_ensembles(
    neurons_seed, targets_type, lstm_init_type, n_hdc, hdc_concentration):
  """Create the ensembles for the Head direction cells."""
  head_direction_ensembles = [
      ensembles.HeadDirectionCellEnsemble(
          n,
          concentration=con,
          seed=neurons_seed,
          soft_targets=targets_type,
          soft_init=lstm_init_type)
      for n, con in zip(n_hdc, hdc_concentration)
  ]
  return head_direction_ensembles




def encode_initial_conditions(init_pos, init_hd, place_cell_ensembles,
                              head_direction_ensembles):
  """Encodes initial positions and head directions into ensemble activations."""
  # init_pos/init_hd are [B, 2] and [B, 1] tensors
  initial_conds = []
  for ens in place_cell_ensembles:
    # ens.get_init returns [B, 1, N], we squeeze the time dimension (1)
    initial_conds.append(
        ens.get_init(init_pos.unsqueeze(1)).squeeze(1))
  for ens in head_direction_ensembles:
    # ens.get_init returns [B, 1, N], we squeeze the time dimension (1)
    initial_conds.append(
        ens.get_init(init_hd.unsqueeze(1)).squeeze(1))
  return initial_conds

def get_targets(target_pos, target_hd, place_cell_ensembles,
                head_direction_ensembles):
  """Generates ensemble targets for the full trajectory."""
  # target_pos/target_hd are [B, T, 2] and [B, T, 1] tensors
  targets = []
  for ens in place_cell_ensembles:
    targets.append(ens.get_targets(target_pos))
  for ens in head_direction_ensembles:
    targets.append(ens.get_targets(target_hd))
  return targets

# --- Plotting/Scoring Functions (NumPy/Matplotlib) ---

def get_scores_and_plot(scorer, data_abs_xy, activations, directory, filename,
                        plot_graphs=True, nbins=20, cm="jet",
                        sort_by_score_60=True):
  """Calculate grid scores and generate plots."""
  
  # Reshape: [B, T, D] -> [B*T, D]
  xy = data_abs_xy.reshape(-1, data_abs_xy.shape[-1])
  act = activations.reshape(-1, activations.shape[-1])
  n_units = act.shape[1]
  
  # Get the rate-map for each unit
  rate_maps = [
      scorer.calculate_ratemap(xy[:, 0], xy[:, 1], act[:, i])
      for i in range(n_units)
  ]
  
  # Get the scores
  score_60, score_90, max_60_mask, max_90_mask, sacs = zip(
      *[scorer.get_scores(rate_map) for rate_map in rate_maps])
  
  # Sort by score
  if sort_by_score_60:
    ordering = np.argsort(-np.array(score_60))
  else:
    ordering = range(n_units)
  
  if plot_graphs:
    # Plotting logic (similar to original)
    cols = 16
    rows = int(np.ceil(n_units / cols))
    
    # Use 2*rows for both ratemap and SAC
    fig = plt.figure(figsize=(24, rows * 4))
    
    for i in range(n_units):
      index = ordering[i]
      
      # Ratemap subplot (top row)
      rf_ax = fig.add_subplot(rows * 2, cols, i + 1)
      title = "%d (%.2f)" % (index, score_60[index])
      scorer.plot_ratemap(rate_maps[index], ax=rf_ax, title=title, cmap=cm)
      
      # SAC subplot (bottom row)
      acr_ax = fig.add_subplot(rows * 2, cols, n_units + i + 1)
      scorer.plot_sac(sacs[index], 
                      mask_params=max_60_mask[index], 
                      ax=acr_ax, cmap=cm)

    # Save to PDF
    filename = os.path.join(directory, filename)
    with PdfPages(filename) as pdf:
      pdf.savefig(fig)
    plt.close(fig)

  # Return max scores and best mask separation parameters
  return (np.max(score_60), np.max(score_90), 
          max_60_mask[ordering[0]], max_90_mask[ordering[0]])