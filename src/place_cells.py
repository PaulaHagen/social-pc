"""
This code was modified from Ganguli Lab (Stanford)
https://github.com/ganguli-lab/grid-pattern-formation
"""

import numpy as np
import torch
import scipy

class PlaceCells(object):

    def __init__(self, options, centers=None):
        self.Np = options.Np
        self.sigma = options.place_cell_rf
        self.surround_scale = options.surround_scale
        self.box_width = options.box_width
        self.box_height = options.box_height
        self.device = options.device
        self.softmax = torch.nn.Softmax(dim=-1)
        
        # Randomly tile place cell centers across environment
        if centers is None:
            np.random.seed(0)
            centers_x = np.random.uniform(-self.box_width/2, self.box_width/2, (self.Np,))
            centers_y = np.random.uniform(-self.box_height/2, self.box_height/2, (self.Np,))
            self.centers = torch.tensor(np.vstack([centers_x, centers_y]).T, dtype=torch.float32)
            # If using a GPU, put on GPU
            self.centers = self.centers.to(self.device)
            # self.centers = torch.tensor(np.load('models/example_pc_centers.npy')).cuda()
        # centers can also be passed in as an argument, when using a pretrained model with fixed place cells
        else:
            self.centers = centers.to(self.device)

    def get_activation(self, pos):
        '''
        Get place cell activations for a given position.

        Args:
            pos: 2d position of shape [batch_size, sequence_length, 2].

        Returns:
            outputs: Place cell activations with shape [batch_size, sequence_length, Np].
        '''
        # Compute distance from position to place cell centers
        d = torch.abs(pos[:, :, None, :] - self.centers[None, None, ...]).float()
        dist = (d**2).sum(-1)

        # Normalize with softmax -> Difference of Softmax
        outputs = self.softmax(-dist/(2*self.sigma**2)) - self.softmax(-dist/(2*self.surround_scale*self.sigma**2))

        # Shift and scale outputs so that they lie in [0,1].
        min_output,_ = outputs.min(-1,keepdims=True)
        outputs += torch.abs(min_output)
        outputs /= outputs.sum(-1, keepdims=True)
        return outputs

    def get_nearest_cell_pos(self, activation, k=3):
        '''
        Decode position using centers of k maximally active place cells.
        
        Args: 
            activation: Place cell activations of shape [batch_size, sequence_length, Np].
            k: Number of maximally active place cells with which to decode position.

        Returns:
            pred_pos: Predicted 2d position with shape [batch_size, sequence_length, 2].
        '''
        _, idxs = torch.topk(activation, k=k)
        pred_pos = self.centers[idxs].mean(-2)
        return pred_pos
