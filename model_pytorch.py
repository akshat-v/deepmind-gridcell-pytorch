import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F

def displaced_linear_initializer(module, input_size, displace, dtype=torch.float32):
    """Custom initialization for linear layer weights."""
    stddev = 1.0 / np.sqrt(input_size)
    
   
    try:
        init.trunc_normal_(
            module.weight,
            mean=displace * stddev,
            std=stddev,
            # Clipping boundaries: roughly -2*stddev to 2*stddev 
            a=-2.0 * stddev, 
            b=2.0 * stddev
        )
    except AttributeError:
        init.normal_(module.weight, mean=displace * stddev, std=stddev)
        # Manually clip values: 2 * stddev away from mean
        with torch.no_grad():
            max_val = displace * stddev + 2 * stddev
            min_val = displace * stddev - 2 * stddev
            module.weight.clamp_(min=min_val, max=max_val)


    # Initialize bias if present
    if module.bias is not None:
        init.zeros_(module.bias)


class GridCellsNetwork(nn.Module):
    """The PyTorch implementation of the Grid Cell Recurrent Network."""

    def __init__(self,
                 target_ensembles,
                 nh_lstm,
                 nh_bottleneck,
                 nh_embed=None,
                 dropoutrates_bottleneck=None,
                 bottleneck_weight_decay=0.0, # For loss/regularization outside
                 bottleneck_has_bias=False,
                 init_weight_disp=0.0):
        super(GridCellsNetwork, self).__init__()
        
        self._target_ensembles = target_ensembles
        self._nh_lstm = nh_lstm
        self._nh_bottleneck = nh_bottleneck
        self._init_weight_disp = init_weight_disp
        self._bottleneck_weight_decay = bottleneck_weight_decay

        # Input size is fixed for the rat simulator: [v, sin(phi), cos(phi)] = 3
        self._lstm_input_size = 3 
        
        # 1. LSTM Core
        self.lstm = nn.LSTM(
            input_size=self._lstm_input_size,
            hidden_size=nh_lstm,
            num_layers=1,
            batch_first=True # Input/Output: [Batch, Seq, Feature]
        )

        # 2. Initialization Network (for initial LSTM state)
        total_init_size = sum(e.n_cells for e in target_ensembles)
        self.init_linear_h = nn.Linear(total_init_size, nh_lstm)
        self.init_linear_c = nn.Linear(total_init_size, nh_lstm)

        # 3. Bottleneck layer
        self.bottleneck_linear = nn.Linear(nh_lstm, nh_bottleneck, bias=bottleneck_has_bias)
        # Apply custom initialization
        displaced_linear_initializer(self.bottleneck_linear, nh_lstm, init_weight_disp)

        # 4. Output layers (Projections to ensembles)
        self.ens_outputs = nn.ModuleList()
        if dropoutrates_bottleneck is None:
            dropoutrates_bottleneck = [1.0]
        
        # Calculate slices for partitioned dropout (based on original model.py)
        nh_per_pop = int(nh_bottleneck / len(dropoutrates_bottleneck))
        self.dropoutrates = dropoutrates_bottleneck
        self._pop_slices = []
        start = 0
        for _ in self.dropoutrates:
            end = min(start + nh_per_pop, nh_bottleneck)
            self._pop_slices.append(slice(start, end))
            start = end
        
        for ens in target_ensembles:
            linear = nn.Linear(nh_bottleneck, ens.n_cells)
            # Apply custom initialization
            displaced_linear_initializer(linear, nh_bottleneck, init_weight_disp)
            self.ens_outputs.append(linear)


    def forward(self, init_conds, vels):
        """
        Args:
            init_conds: List of tensors for initial ensemble activations. [B, N_i]
            vels: Translational and angular velocities [B, T, 3]
        
        Returns:
            ens_targets: List of output logits for each ensemble. [B, T, N_i]
            bottleneck: The pre-dropout bottleneck output. [B, T, nh_bottleneck]
            lstm_output: The raw LSTM hidden output. [B, T, nh_lstm]
        """
        # 1. Prepare initial state (h0, c0)
        concat_init = torch.cat(init_conds, dim=-1) # [B, total_init_size]
        init_h = self.init_linear_h(concat_init).unsqueeze(0) # [1, B, nh_lstm]
        init_c = self.init_linear_c(concat_init).unsqueeze(0) # [1, B, nh_lstm]
        initial_state = (init_h.contiguous(), init_c.contiguous())
        
        # 2. Run LSTM
        # output_seq shape: [B, T, nh_lstm]
        output_seq, (h_final, c_final) = self.lstm(vels, initial_state)
        lstm_output = output_seq
        
        # 3. Bottleneck
        bottleneck = self.bottleneck_linear(lstm_output) # [B, T, nh_bottleneck]

        # 4. Apply Partitioned Dropout
        bottleneck_dropped = bottleneck
        if any(rate < 1.0 for rate in self.dropoutrates):
            dropped_pops = []
            for rate, pop_slice in zip(self.dropoutrates, self._pop_slices):
                pop = bottleneck[:, :, pop_slice]
                if self.training and rate < 1.0:
                    pop = F.dropout(pop, p=1.0 - rate, training=self.training)
                dropped_pops.append(pop)
            bottleneck_dropped = torch.cat(dropped_pops, dim=-1) # [B, T, nh_bottleneck]
        
        # 5. Output projections
        ens_targets = [ens_output(bottleneck_dropped) for ens_output in self.ens_outputs]
        
        # Return for training/evaluation
        return ens_targets, bottleneck, lstm_output