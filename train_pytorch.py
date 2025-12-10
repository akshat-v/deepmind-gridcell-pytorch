import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset

import numpy as np
import os
import sys
import math 


import model_pytorch as model
import ensembles_pytorch as ensembles
import utils_pytorch as utils

import scores

# ==========================================
# 1. THE RAT SIMULATOR (Data Generator)
# ==========================================
class RatSimulator:
    """Generates trajectories matching dataset_reader.py outputs."""
    def __init__(self, batch_size=10, steps=100):
        self.batch_size = batch_size
        self.steps = steps
        # Parameters from Supplementary Table 1 (from trainsimulated.py)
        self.p = {
            'L': 2.2, 'd': 0.03, 'dt': 0.02,
            'sigma_v': 0.13, 'sigma_phi': 330.0,
            'rho_RH': 0.25, 'delta_RH': 90.0
        }

    def avoid_wall(self, x, y, theta, v):
        L_half = self.p['L'] / 2
        d = self.p['d']
        in_perimeter = (x < -L_half + d) or (x > L_half - d) or \
                       (y < -L_half + d) or (y > L_half - d)
        
        if not in_perimeter:
            return theta, v

        v_new = v * self.p['rho_RH']
        angle_to_center = np.arctan2(-y, -x) 
        diff = angle_to_center - theta
        diff = (diff + math.pi) % (2 * math.pi) - math.pi
        turn_rad = np.deg2rad(self.p['delta_RH'])
        theta_new = theta + (turn_rad if diff > 0 else -turn_rad)
        return theta_new, v_new

    def generate_batch(self):
        """Generates a batch of trajectories."""
        batch_init_pos = []
        batch_init_hd = []
        batch_ego_vel = []
        batch_target_pos = []
        batch_target_hd = []

        for _ in range(self.batch_size):
            x = np.random.uniform(-self.p['L']/2, self.p['L']/2)
            y = np.random.uniform(-self.p['L']/2, self.p['L']/2)
            # Use math.pi here to avoid potential np.pi shadowing issue
            theta = np.random.uniform(-math.pi, math.pi) 
            
            
            batch_init_pos.append([x, y])
            batch_init_hd.append([theta])
            
            traj_vel = []
            traj_pos = []
            traj_hd = []
            
            for _ in range(self.steps):
                v = np.random.rayleigh(self.p['sigma_v'])
                sigma_rad = np.deg2rad(self.p['sigma_phi'])
                omega = np.random.normal(0, sigma_rad)
                
                theta, v = self.avoid_wall(x, y, theta, v)
                
                dx = v * np.cos(theta) * self.p['dt']
                dy = v * np.sin(theta) * self.p['dt']
                dtheta = omega * self.p['dt']
                
                x = np.clip(x + dx, -self.p['L']/2, self.p['L']/2)
                y = np.clip(y + dy, -self.p['L']/2, self.p['L']/2)
                
     
                theta = (theta + dtheta + math.pi) % (2 * math.pi) - math.pi 
                
                # Inputs: [v, sin(phi), cos(phi)]
                traj_vel.append([v, np.sin(omega), np.cos(omega)])
                # Targets: [x, y] and [theta]
                traj_pos.append([x, y])
                traj_hd.append([theta])

            batch_ego_vel.append(traj_vel)
            batch_target_pos.append(traj_pos)
            batch_target_hd.append(traj_hd)

        return (np.array(batch_init_pos, dtype=np.float32), 
                np.array(batch_init_hd, dtype=np.float32), 
                np.array(batch_ego_vel, dtype=np.float32), 
                np.array(batch_target_pos, dtype=np.float32), 
                np.array(batch_target_hd, dtype=np.float32))

# ==========================================
# 2. PYTORCH DATA GENERATOR (Modified)
# ==========================================

class RatDataGenerator(IterableDataset):
    """A streaming dataset yielding batches of rat simulation data."""
    def __init__(self, simulator):
        self.simulator = simulator
        
    def __iter__(self):
        # This makes the generator infinite, as is appropriate for training loops
        while True:
            # Generate the full batch as NumPy arrays
            data = self.simulator.generate_batch()
            # Convert to Tensors
            yield tuple(torch.from_numpy(d) for d in data) # <-- Yields a full batch (B, T, D)

def create_dataloader(batch_size, steps):
    sim = RatSimulator(batch_size=batch_size, steps=steps)
    data_generator = RatDataGenerator(sim)
    
    return DataLoader(
        data_generator,
        batch_size=None, # <-- NO BATCHING, the generator yields the batch
        shuffle=False, 
        num_workers=0, 
    )

# ==========================================
# 3. CONFIGURATION & TRAINING (Modified)
# ==========================================

class Config:
    # Task (from original train.py)
    task_env_size = 2.2
    task_neurons_seed = 8341
    task_targets_type = 'softmax'
    task_lstm_init_type = 'softmax'
    task_n_pc = [256]
    task_pc_scale = [0.01]
    task_n_hdc = [12]
    task_hdc_concentration = [20.0]
    # Model
    model_nh_lstm = 128
    model_nh_bottleneck = 256
    model_dropout_rates = [0.5]
    model_weight_decay = 1e-5
    model_bottleneck_has_bias = False
    model_init_weight_disp = 0.0
    # Training
    training_epochs = 100
    training_steps_per_epoch = 1000
    training_minibatch_size = 10
    training_lr = 1e-5
    training_momentum = 0.9
    training_clipping = 1e-5
    # Save/Eval
    saver_results_directory = 'pytorch_results'
    saver_eval_time = 10 # Evaluate every 10 epochs
    training_evaluation_minibatch_size = 4000 # Batch size for evaluation

FLAGS = Config()
os.makedirs(FLAGS.saver_results_directory, exist_ok=True)


def calculate_total_loss(predictions, targets, target_ensembles, net, flags):
    """Calculates total loss (ensemble losses + L2 regularization)."""
    ens_losses = []
    for ens, pred, target in zip(target_ensembles, predictions, targets):
        ens_losses.append(ens.loss(pred, target))
    
    total_loss = torch.sum(torch.stack(ens_losses))

    # Add L2 regularization on bottleneck and output layer weights
    l2_loss = 0.0
    if flags.model_weight_decay > 0:
         # L2 for the bottleneck layer (only weight 'W')
        l2_loss += (flags.model_weight_decay * torch.sum(net.bottleneck_linear.weight**2))

        # L2 for the ensemble output layers (only weight 'W')
        for output_layer in net.ens_outputs:
            l2_loss += (flags.model_weight_decay * torch.sum(output_layer.weight**2))
        
    return total_loss + l2_loss

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- A. Data Pipeline ---
    dataloader = create_dataloader(
        batch_size=FLAGS.training_minibatch_size,
        steps=100
    )
    # data_iterator is created outside the loop to stream continuously
    data_iterator = iter(dataloader) 

    # --- B. Ensembles & Model ---
    place_cell_ensembles = utils.get_place_cell_ensembles(
        env_size=FLAGS.task_env_size, neurons_seed=FLAGS.task_neurons_seed,
        targets_type=FLAGS.task_targets_type, lstm_init_type=FLAGS.task_lstm_init_type,
        n_pc=FLAGS.task_n_pc, pc_scale=FLAGS.task_pc_scale
    )
    head_direction_ensembles = utils.get_head_direction_ensembles(
        neurons_seed=FLAGS.task_neurons_seed, targets_type=FLAGS.task_targets_type,
        lstm_init_type=FLAGS.task_lstm_init_type, n_hdc=FLAGS.task_n_hdc,
        hdc_concentration=FLAGS.task_hdc_concentration
    )
    target_ensembles = place_cell_ensembles + head_direction_ensembles

    net = model.GridCellsNetwork(
        target_ensembles=target_ensembles,
        nh_lstm=FLAGS.model_nh_lstm,
        nh_bottleneck=FLAGS.model_nh_bottleneck,
        dropoutrates_bottleneck=FLAGS.model_dropout_rates,
        bottleneck_weight_decay=FLAGS.model_weight_decay,
        bottleneck_has_bias=FLAGS.model_bottleneck_has_bias,
        init_weight_disp=FLAGS.model_init_weight_disp
    )

    # Move model and ensembles to device
    net.to(device)
    for ens in target_ensembles:
        ens.to(device)

    # --- C. Training Setup ---
    optimizer = optim.RMSprop(
        net.parameters(), 
        lr=FLAGS.training_lr,
        momentum=FLAGS.training_momentum,
    )

    # --- D. Training Loop ---
    for epoch in range(FLAGS.training_epochs):
        net.train() # Set model to training mode
        epoch_loss_acc = []
        
        for step in range(FLAGS.training_steps_per_epoch):
            # Fetch data and move to device (NO SQUEEZE NEEDED due to batch_size=None)
            (init_pos, init_hd, ego_vel, target_pos, target_hd) = next(data_iterator)
            init_pos = init_pos.to(device)
            init_hd = init_hd.to(device)
            ego_vel = ego_vel.to(device)
            target_pos = target_pos.to(device)
            target_hd = target_hd.to(device)

            # 1. Get initial conditions and targets
            initial_conds = utils.encode_initial_conditions(init_pos, init_hd, place_cell_ensembles, head_direction_ensembles)
            targets = utils.get_targets(target_pos, target_hd, place_cell_ensembles, head_direction_ensembles)

            # 2. Forward pass
            predictions, _, _ = net(initial_conds, ego_vel)
            
            # 3. Calculate loss
            loss = calculate_total_loss(predictions, targets, target_ensembles, net, FLAGS)
            
            # 4. Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient Clipping (based on original train.py)
            nn.utils.clip_grad_norm_(net.parameters(), FLAGS.training_clipping)
            
            optimizer.step()
            
            epoch_loss_acc.append(loss.item())

        mean_loss = np.mean(epoch_loss_acc)
        print(f"Epoch {epoch+1}/{FLAGS.training_epochs} - Mean Loss: {mean_loss:.4f}")

        # --- E. Evaluation ---
        if (epoch + 1) % FLAGS.saver_eval_time == 0:
            print("Running evaluation and plotting...")
            net.eval() # Set model to evaluation mode
            
            # Generate a large batch for evaluation (plotting)
            eval_sim = RatSimulator(batch_size=FLAGS.training_evaluation_minibatch_size, steps=100)
            (init_pos, init_hd, ego_vel, target_pos, target_hd) = eval_sim.generate_batch()
            
            # Convert to Tensors and run forward pass
            init_pos = torch.from_numpy(init_pos).to(device)
            init_hd = torch.from_numpy(init_hd).to(device)
            ego_vel = torch.from_numpy(ego_vel).to(device)
            
            with torch.no_grad():
                initial_conds = utils.encode_initial_conditions(init_pos, init_hd, place_cell_ensembles, head_direction_ensembles)
                _, bottleneck_out, _ = net(initial_conds, ego_vel)

            # Collect results (move back to CPU for NumPy/Matplotlib)
            res_pos_xy = target_pos # Already NumPy
            res_bottleneck = bottleneck_out.cpu().numpy()

            # Setup scorer (environment range from original dataset_reader.py)
            starts = [0.2] * 10
            ends = np.linspace(0.4, 1.0, num=10)
            masks_parameters = zip(starts, ends.tolist())
            coord_range = ((-1.1, 1.1), (-1.1, 1.1))
            scorer = scores.GridScorer(20, coord_range, masks_parameters)

            # Plot
            filename = f"rates_and_sac_epoch_{epoch+1}.pdf"
            utils.get_scores_and_plot(
                scorer,
                res_pos_xy,
                res_bottleneck,
                FLAGS.saver_results_directory,
                filename,
                sort_by_score_60=True,
            )
            print(f"Saved evaluation plot to {os.path.join(FLAGS.saver_results_directory, filename)}")

# Main execution block
if __name__ == '__main__':
    train()