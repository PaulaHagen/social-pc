"""
This code was modified from Ganguli Lab (Stanford)
https://github.com/ganguli-lab/grid-pattern-formation
"""

import torch

class RNN(torch.nn.Module):
    def __init__(self, options, place_cells):
        super(RNN, self).__init__()
        self.Nh = options.Nh
        self.Np = options.Np
        self.sequence_length = options.sequence_length
        self.weight_decay = options.weight_decay
        self.place_cells = place_cells
        self.options = options
        # when dual_agent is True, inputs are: self_v (2 dims) + other_info  + objects_info
        # total input size = 5. Otherwise just 2 (x,y velocity).
        if options.model_type == "single_agent":
            self.input_size = 2 
        elif options.task == "allo-follow" or options.task == "allo-avoid" or options.task == "allo-ignore" or options.model_type == "before_dual_agent" or options.task == "random-weights":
            self.input_size = 11 # 2 vel plus 3 landmarks -> 3 distance values, 6 coordinates
        elif options.task == "ego-follow":
            self.input_size = 4 # 2 vel plus 9 landmarks plus 1 distance between agent plus 1 for other agent heading
        else:
            print("You have selected the wrong model_type and/or task")
        
        # Layer definition
        self.encoder = torch.nn.Linear(self.Np, self.Nh, bias=False)   # Encodes initial place cell activation to initial hidden state of RNN
        self.RNN = torch.nn.RNN(input_size=self.input_size,   # Velocity input is 2D (x and y velocity)
                                hidden_size=self.Nh,
                                nonlinearity=options.activation, # e.g. relu
                                batch_first=False,
                                bias = False)
        self.decoder = torch.nn.Linear(self.Nh, self.Np, bias=False)  # Decodes hidden cell activations to place cell activations (output)
        self.softmax = torch.nn.Softmax(dim=-1) # softmax layer for output normalization

    def pass_h(self, inputs,  ablate_input=None, ablate_idx=None):
        '''
        Passes inputs through the RNN layer. Initial place cell activations (p0) are first passed through an encoder and then to RNN.
        Options for ablation experiment (ablating either parts of the input or selected neurons from the hidden layer).

        Args:
            inputs (tensor): Batch of 2d velocity inputs with shape [batch_size, sequence_length, 2]
            ablate_input (str or None): input part to ablate ('dist', 'landmarks', 'other_agent', 'vel'), default is None
            ablate_idx (tensor or None): hidden neuron IDs to ablate, default is None

        Returns: 
            h_out (tensor): Hidden cell activations of shape [batch_size, sequence_length, Nh]
        '''
        if self.options.model_type == "dual_agent" or self.options.model_type == "before_dual_agent":
            self_v, other_info, p0 = inputs
            if ablate_input == 'dist':
                other_info[:,:,:3]= torch.zeros_like(other_info[:,:,:3]) # other_info contains 3 dist. values, then 6 coordinate values
            elif ablate_input == 'landmarks':
                other_info[:,:,3:]= torch.zeros_like(other_info[:,:,3:])
            elif ablate_input == 'other_agent':
                other_info = torch.zeros_like(other_info)
            elif ablate_input == 'vel':
                self_v = torch.zeros_like(self_v)
            v = torch.cat([self_v, other_info], dim=-1) # shape [T, B, input_size]
        else:
            v, p0 = inputs
        init_state = self.encoder(p0).unsqueeze(0)

        # Ablating whole cells
        if ablate_idx is not None:
            # We need to unroll RNN, to also ablate influence of a cell on the other recurrent cells
            rnn_cell = torch.nn.RNNCell(input_size=self.input_size, hidden_size=self.Nh, nonlinearity='relu', bias=False)

            # Copy weights from RNN layer (do the same for biases, if you have them)
            rnn_cell.weight_ih.data.copy_(self.RNN.weight_ih_l0.data)
            rnn_cell.weight_hh.data.copy_(self.RNN.weight_hh_l0.data)
            
            # iterate over h_t
            h = []
            h_t = init_state.squeeze(0) # initial state -> shape [B, Nh] 
            for t in range(v.shape[0]):
                h_t = rnn_cell(v[t, :,:], h_t) # h_t shape: [B, Nh]
                h_t[:, ablate_idx] = 0.0 # when commenting out this line, result is the same as h_out below
                h.append(h_t)

            # put all h_t together
            h_out = torch.stack(h, dim=0)
        
        else:
            h_out, h_n = self.RNN(v, init_state) # init_state is the initial state of the RNN layer, it is the output of the encoder

        return h_out
    

    def predict(self, inputs,  ablate_input=None, ablate_idx=None):
        '''
        Predicts place cell encodings (output) by passing inputs through the network and decoding the hidden state into place cell outputs.
        Options for ablation experiment (ablating either parts of the input or selected neurons from the hidden layer).

        Args:
            inputs (tensor): Batch of 2d velocity inputs + initial place cell activations with shape [batch_size, sequence_length, 2+Np]
            ablate_input (str or None): input part to ablate ('dist', 'landmarks', 'other_agent', 'vel'), default is None
            ablate_idx (tensor or None): hidden neuron IDs to ablate, default is None

        Returns: 
            place_preds (tensor): Predicted place cell activations with shape [batch_size, sequence_length, Np]
            h_out (tensor): Hidden cell activations of shape [batch_size, sequence_length, Nh]
        '''
        h_out = self.pass_h(inputs, ablate_input, ablate_idx)
        place_preds = self.decoder(h_out)

        return place_preds, h_out


    def loss(self, inputs, pc_outputs, true_pos=None):
        '''
        Compute avg. loss and decoding error.

        Args:
            inputs (tensor): Batch of 2d velocity inputs with shape [batch_size, sequence_length, 2]
            pc_outputs (tensor): Ground truth place cell activations with shape [batch_size, sequence_length, Np]
            true_pos (tensor): Ground truth 2d position with shape [batch_size, sequence_length, 2]

        Returns:
            loss (float): Avg. loss for this training batch
            err (float): Avg. decoded position error in cm
        '''
        y = pc_outputs
        preds, _ = self.predict(inputs)
        yhat = self.softmax(preds)
        loss = -(y*torch.log(yhat)).sum(-1).mean()
        
        # Compute decoding error
        if true_pos is not None:
            pred_pos = self.place_cells.get_nearest_cell_pos(preds)
            err = torch.sqrt(((true_pos - pred_pos)**2).sum(-1)).mean()
        else:
            err = None

        return loss, err