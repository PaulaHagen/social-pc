"""
Part of this code was modified from Ganguli Lab (Stanford)
https://github.com/ganguli-lab/grid-pattern-formation
"""

import torch
import numpy as np

def generate_landmarks(num_envs=10, num_landmarks=3, box_width=2.2):
    """
    Generates a given number of landmarks for a given number of environments and box_width. 
    Coordinates are chosen randomly from within the environment boundaries.
    (Right now, it can only deal with square environments.)

    Args:
        num_envs (int): number of environments to generate
        num_landmarks (int): number of landmarks to generate
        box_width (float): width of the (square) environment

    Returns:
        landmarks (tensor): landmark coordinates shape (num_envs, num_landmarks, 2)
    """
    upper_end = box_width/2
    lower_end = -box_width/2
    landmarks = (upper_end - lower_end) * torch.rand(num_envs, num_landmarks, 2) + lower_end
    return landmarks


class TrajectoryGenerator(object):

    def __init__(self, options, place_cells,landmarks=None, generalization_type=None):
        self.options = options
        self.place_cells = place_cells
        self.num_envs = options.num_envs
        self.device = options.device
        self.generalization_type = generalization_type
        if landmarks is None:
            self.landmarks = torch.zeros([self.num_envs, 3, 2], device=self.device)  # default to empty tensor of landmarks
        else:
            self.landmarks = landmarks.to(self.device)
            

    def avoid_outer_wall(self, position, hd, box_width, box_height):
        '''
        Computes distance and angle to nearest wall. Returns whether the agent is in the border region and a suggested turn angle.

        Args:
            position (tensor): 2d position of shape [batch_size, 2].
            hd (tensor): head direction of shape [batch_size].
            box_width (float): width of box environment.
            box_height (float): height of box environment.
        Returns:
            is_near_wall (tensor): boolean tensor of shape [batch_size] indicating whether each position is in the border region.
            turn_angle (tensor): angles by which to turn to avoid wall
        '''
        # Get distance to nearest wall
        x = position[:, 0]
        y = position[:, 1]
        dists = torch.stack([box_width / 2 - x, box_height / 2 - y, box_width / 2 + x, box_height / 2 + y]) # distances from [right, top, left, bottom] walls
        d_wall = dists.min(dim=0).values

        # Compute angle to nearest wall
        angles_to_walls = torch.arange(4, device=self.device) * torch.pi / 2   # [0, pi/2, pi, 3pi/2] angles corresponding to [right, top, left, bottom] walls
        closest_wall = dists.argmin(dim=0)
        angle_to_closest_wall = angles_to_walls[closest_wall]  # angle where the distance is smallest (i.e. closest wall)
        hd = torch.remainder(hd, 2 * torch.pi) # modulus
        angle_to_wall = hd - angle_to_closest_wall
        angle_to_wall = torch.remainder(angle_to_wall + torch.pi, 2 * torch.pi) - torch.pi
        
        # Is near wall, if agent is within border region and facing towards the wall (angle to wall < 90 degrees)
        is_near_wall = (d_wall < self.border_region) * (torch.abs(angle_to_wall) < torch.pi / 2)

        # Turn angle is in the same direction the agent is already leaning, with the respect to the wall
        # and the stronger the more the agent is facing towards the wall (up to a maximum of 90 degree turn)
        turn_angle = torch.zeros_like(hd, device=self.device)
        turn_angle[is_near_wall] = torch.sign(angle_to_wall[is_near_wall]) * (torch.pi / 2 - torch.abs(angle_to_wall[is_near_wall]))

        return is_near_wall, turn_angle


    def steering_other_agent(self, avoid, self_position, other_position, hd):
        '''
        Computes the angled towards other agent's position. If avoid=True, avoids the other agent within the minimal radius.
        Otherwise, suggests a turn angle to follow the other agent.
        
        Args:
            avoid (Bool): (avoid if True, otherwise follow)
            self_position (tensor): 2d position of self of shape [batch_size, 2].
            other_position (tensor): 2d position of other of shape [batch_size, 2].
            hd (tensor): head direction of self of shape [batch_size].
        Returns:
            turn_angle (tensor): angle by which to turn to avoid other agent
        '''
        # Calculate vector from self to the other agent's position (for all trajectories)
        x_self = self_position[:, 0]
        y_self = self_position[:, 1]
        x_other = other_position[:, 0]
        y_other = other_position[:, 1]
        dx = x_other - x_self
        dy = y_other - y_self

        # Determine angle to other agent, which will be the suggested turn_angle
        angle_to_other = torch.atan2(dy, dx)

        # smallest angle difference desired - current heading
        turn_angle = torch.zeros_like(hd, device=self.device)
        
        # EITHER avoidance within a radius:
        if avoid==True:
            # Determine if other agent is within a certain distance
            distance = torch.sqrt(dx**2 + dy**2)
            min_distance = 0.5
            is_too_close = distance < min_distance # this is over all batches
            angle_away = angle_to_other + torch.pi

            # smallest angle difference desired - current heading
            turn_angle[is_too_close] = torch.remainder(angle_away[is_too_close] - hd[is_too_close] + torch.pi, 2 * torch.pi) - torch.pi
        
        # OR following behaviour:
        else:
            turn_angle = torch.remainder(angle_to_other - hd + torch.pi, 2 * torch.pi) - torch.pi

        # limit turning rate to +/- pi/2 for a smoother evasive maneuver
        turn_angle = torch.clamp(turn_angle, -torch.pi / 2, torch.pi / 2)

        return turn_angle


    def get_distances_from_landmarks(self, agent_positions, landmarks_batches):
        '''
        Calculates distances between a list of landmarks and an agent's positions -> over all trajectories and timesteps.
        '''
        # Expand dimensions for broadcasting
        diff = agent_positions[:, :, None, :] - landmarks_batches[:, None, :, :]  # shape: [B, T, 3, 2]
        dists = torch.linalg.norm(diff, dim=-1) # shape: [B, T, 3]

        return dists
    

    def generate_trajectory(self, box_width, box_height, batch_size, other_positions=None, other_agent=False):
        '''
        Generates random walks (number = batch_size) in a rectangular box (box_width x box_height). 
        Options for generalization experiments (e.g. 2x speed) -> defined in TrajectoryGenerator instantiation.
        If trajectories are for the "self" agent (other_agent=False), turning angles towards the other (as given by other_positions) are added in following condition
        -> no longer a "random" walk. In the avoid condition, the other agent is avoided.
        The other agent trajectory is generated with random updates only.

        Args:
            box_width (float): width of box environment.
            box_height (float): height of box environment.
            batch_size (int): number of trajectories to generate.
            other_positions (tensor): positions of the other agent to follow/avoid (if self agent).
            other_agent (Bool): if True, trajectories are generated for the other agent (False -> self agent)
        
        Returns:
            traj (dict): dictionary containing trajectory variables.
        '''
        seq_len = self.options.sequence_length
        dt = 0.02 # time step increment (seconds)
        sigma = 5.76 * 2  # stdev rotation velocity (rads/sec)
        b = 0.26 * 2 * torch.pi # forward velocity rayleigh dist scale (m/sec)
        mu = 0.0   # turn angle bias -> 5.0* torch.pi would make agent go in circles
        self.border_region = 0.03  # meters

        # Initialize variables
        position = torch.zeros([batch_size, seq_len + 2, 2], device=self.device)
        head_dir = torch.zeros([batch_size, seq_len + 2], device=self.device)
        position[:, 0, 0] = box_width * torch.rand(batch_size, device=self.device) - box_width/2
        position[:, 0, 1] = box_height * torch.rand(batch_size, device=self.device) - box_height/2
        head_dir[:, 0] = (2*torch.pi) * torch.rand(batch_size, device=self.device)
        velocity = torch.zeros([batch_size, seq_len + 2], device=self.device)

        # Generate sequence of random boosts and turns
        random_turn = torch.normal(mean=mu, std=sigma, size=(batch_size, seq_len + 1), device=self.device)
        random_vel = torch.as_tensor(np.random.rayleigh(b, [batch_size, seq_len + 1]), device=self.device)
        v = torch.abs(torch.normal(mean=0, std=b * torch.pi / 2, size=(batch_size,), device=self.device))

        for t in range(seq_len + 1):
            # Update velocity
            v = random_vel[:, t]

            # only for generalization experiments
            if self.generalization_type == 'own_speed_2x' and not other_agent:
                v *=2
            elif self.generalization_type == 'own_speed_5x' and not other_agent:
                v *=5
            elif self.generalization_type == 'other_speed_2x' and other_agent:
                v *=2
            elif self.generalization_type == 'other_speed_5x' and other_agent:
                v *=5
            elif self.generalization_type == 'other_stagnant' and other_agent:
                v = torch.zeros_like(v)

            turn_angle = torch.zeros(batch_size, device=self.device) + dt * random_turn[:, t]

            # If in border region, turn and slow down
            is_near_wall, turn_angle_wall = self.avoid_outer_wall(position[:, t], head_dir[:, t], box_width, box_height)
            v[is_near_wall] *= 0.25

            # Turn angles         
            if other_agent or self.options.task == 'allo-ignore' or self.options.model_type == "single_agent" or self.options.model_type == "before_dual_agent":
                turn_angle_other = torch.zeros(batch_size, device=self.device)
            elif self.options.task == 'allo-avoid':
                turn_angle_other = self.steering_other_agent(avoid=True, self_position=position[:,t], other_position=other_positions[:, t], hd=head_dir[:, t])
            else: 
                turn_angle_other = self.steering_other_agent(avoid=False, self_position=position[:,t], other_position=other_positions[:, t], hd=head_dir[:, t])

            turn_angle += (
                turn_angle_wall
                + turn_angle_other
            )

            # Take a step
            velocity[:, t] = v * dt
            update = velocity[:, t, None] * torch.stack([torch.cos(head_dir[:, t]), torch.sin(head_dir[:, t])], dim=-1)
            position[:, t + 1] = position[:, t] + update

            # Confine position to env space
            position[:, t + 1] = torch.clamp(position[:, t + 1], -box_width / 2, box_width / 2)

            # Rotate head direction
            head_dir[:, t + 1] = head_dir[:, t] + turn_angle

        head_dir = torch.remainder(head_dir + torch.pi, 2 * torch.pi) - torch.pi  # Periodic variable

        traj = {}
        # Input variables
        traj['init_hd'] = head_dir[:, 0, None]
        traj['init_x'] = position[:, 1, 0, None]
        traj['init_y'] = position[:, 1, 1, None]

        traj['ego_v'] = velocity[:, 1:-1]
        # angular difference between subsequent head directions
        # head_dir shape: [batch_size, seq_len + 2]
        # torch.diff gives shape [batch_size, seq_len + 1]
        # we want one angular velocity value per target timestep (seq_len)
        ang_v = torch.diff(head_dir, dim=-1)[:, :-1]  # take first `seq_len` diffs
        # wrap to [-pi, pi]
        ang_v = (ang_v + torch.pi) % (2 * torch.pi) - torch.pi
        traj['ang_vel'] = ang_v
        traj['phi_x'], traj['phi_y'] = torch.cos(ang_v), torch.sin(ang_v)

        # Target variables
        traj['target_hd'] = head_dir[:, 1:-1]
        traj['target_x'] = position[:, 2:, 0]
        traj['target_y'] = position[:, 2:, 1]

        # expose full position and head direction arrays for dual-agent coordination
        traj['position'] = position
        traj['head_dir'] = head_dir

        return traj


    def get_generator(self, batch_size=None, box_width=None, box_height=None):
        '''
        Returns a generator that yields batches of trajectories, calling generate_trajectory() for first the other agent's trajectory and then the self agent.
        Resulting batches separated in model inputs, true outputs (place cell activations) and target positions.
        Function is used during training, for testing, use generate_test_data().

        Args:
            batch_size (int): number of trajectories to generate in each batch.
            box_width (float): width of box environment.
            box_height (float): height of box environment.
        Yields:
            inputs (tuple of tensors): tuple of input variables (velocity, initial place cell activation).
            place_outputs (tensor): place cell activations for target positions.
            pos (tensor): target positions.
        '''
        if not batch_size:
            batch_size = self.options.batch_size
        if not box_width:
            box_width = self.options.box_width
        if not box_height:
            box_height = self.options.box_height
        seq_len = self.options.sequence_length
        
        # Make landmarks-batches tensor
        landmarks = self.landmarks
        batch_per_env = batch_size // self.num_envs
        envs = torch.arange(self.num_envs).to(self.device) # [0,...,9]
        env_idx = torch.repeat_interleave(envs, batch_per_env).to(self.device) # assigns batches to envs -> shape [batch_size]
        landmarks_batches = landmarks[env_idx] # shape [batch_size, 3, 2], content: landmark coordinates repeated
        # expand to [seq_len, batch_size, 3, 2]
        landmarks_t_batches = landmarks_batches.unsqueeze(0).expand(seq_len, -1, -1, -1) # -1 means not changing the size of that dimension

        while True:
            if self.options.model_type == "dual_agent":
                # Make other agent's traj
                traj_other = self.generate_trajectory(box_width, box_height, batch_size, other_agent=True)

                # get position, hd and angular velocity of other agent
                other_pos = torch.stack([traj_other['target_x'], traj_other['target_y']], dim=-1).transpose(0, 1)
                other_hd = traj_other['target_hd'].transpose(0, 1)
                other_ang_vel = traj_other['ang_vel'].transpose(0, 1)

                # Make own trajectory; generate with other agent positions as inputs for following/avoidance
                traj_self = self.generate_trajectory(box_width, box_height, batch_size, other_positions=traj_other.get('position'))

                # also save landmarks and distances from other agent to landmarks
                other_agent_cues = self.get_distances_from_landmarks(traj_other.get('position'), landmarks_batches)
                other_agent_cues = other_agent_cues[:, 2:, :] # for all target position landmarks, there are 2 extra positions for vel calculation that need to be removed
                other_agent_cues = other_agent_cues.permute(1,0,2) #-> change shape from [b,t,3] to [t,b,3] (batch_first=False)

            elif self.options.model_type == "single_agent" or self.options.model_type == "before_dual_agent":
                traj_self = self.generate_trajectory(box_width, box_height, batch_size)
            
            # get velocity, position, hd and angular velocity of self agent
            self_v = torch.stack([traj_self['ego_v'] * torch.cos(traj_self['target_hd']),
                               traj_self['ego_v'] * torch.sin(traj_self['target_hd'])], dim=-1).transpose(0, 1)
            self_pos = torch.stack([traj_self['target_x'], traj_self['target_y']], dim=-1).transpose(0, 1)
            self_hd = traj_self['target_hd'].transpose(0, 1)
            self_ang_vel = traj_self['ang_vel'].transpose(0, 1)

            # get encoding of intial position and place outputs (y)
            place_outputs = self.place_cells.get_activation(self_pos)
            init_pos = torch.stack([traj_self['init_x'], traj_self['init_y']], dim=-1)
            init_actv = self.place_cells.get_activation(init_pos).squeeze()

            if self.options.model_type == "dual_agent":
                other_hd = other_hd.unsqueeze(-1)
                self_hd = self_hd.unsqueeze(-1)
                rel_hd = self_hd - other_hd
                distance = torch.sqrt((self_pos[:, :, 0] - other_pos[:, :, 0]) ** 2 + (self_pos[:, :, 1] - other_pos[:, :, 1]) ** 2).unsqueeze(-1)
                if self.options.task == "ego-follow":
                    other_info = torch.cat([distance, rel_hd], dim=-1)                
                else:
                    landmarks_flat = landmarks_t_batches.flatten(start_dim=2) # landmarks_t_batches is [T,B,3,2] -> becomes [T,B,6]
                    other_info = torch.cat([other_agent_cues, landmarks_flat], dim=-1)
                inputs = (self_v, other_info, init_actv)
                yield (inputs, place_outputs, init_pos)

            elif self.options.model_type == "before_dual_agent":
                # because no other agent has been generated yet, we just use zeros for the other_info input and pass the landmarks tensor as well
                other_agent_cues = torch.zeros(seq_len, batch_size, 3, device=self.device)
                landmarks_flat = landmarks_t_batches.flatten(start_dim=2) # landmarks_t_batches is [T,B,3,2] -> becomes [T,B,6]
                other_info = torch.cat([other_agent_cues, landmarks_flat], dim=-1)
                inputs = (self_v, other_info, init_actv)
                yield (inputs, place_outputs, init_pos)
        
            else:
                inputs = (self_v, init_actv)
                yield (inputs, place_outputs, init_pos)


    def get_test_batch(self, batch_size=None, box_width=None, box_height=None):
        '''
        Returns test batches of trajectories, calling generate_trajectory() for first the other agent's trajectory and then the self agent.
        Resulting batches separated in model inputs, true outputs (place cell activations) and target positions.
        Returns also additional variables for visualization (e.g. head direction).
        
        Args:
            batch_size (int): number of trajectories to generate in each batch.
            box_width (float): width of box environment.
            box_height (float): height of box environment.
        
        Returns:
            inputs (tuple of tensors): tuple of input variables (velocity, initial place cell activation).
            place_outputs (tensor): place cell activations for target positions.
            pos (tensor): target positions.
        '''
        if not batch_size:
            batch_size = self.options.batch_size
        if not box_width:
            box_width = self.options.box_width
        if not box_height:
            box_height = self.options.box_height
        seq_len = self.options.sequence_length

        # Make landmarks-batches tensor
        landmarks = self.landmarks
        batch_per_env = batch_size // self.num_envs
        envs = torch.arange(self.num_envs) # [0,...,9]
        env_idx = torch.repeat_interleave(envs, batch_per_env) # assigns batches to envs -> shape [batch_size]
        landmarks_batches = landmarks[env_idx] # shape [batch_size, 3, 2], content: landmark coordinates repeated
        # expand to [seq_len, batch_size, 3, 2]
        landmarks_t_batches = landmarks_batches.unsqueeze(0).expand(seq_len, -1, -1, -1) # -1 means not changing the size of that dimension

        if self.options.model_type == "dual_agent":
            # Make other agent's traj
            traj_other = self.generate_trajectory(box_width, box_height, batch_size, other_agent = True)

            # get position, hd and angular velocity of other agent
            other_pos = torch.stack([traj_other['target_x'], traj_other['target_y']], dim=-1).transpose(0, 1)
            other_hd = traj_other['target_hd'].transpose(0, 1)
            other_ang_vel = traj_other['ang_vel'].transpose(0, 1)
        
            # Make own trajectory
            traj_self = self.generate_trajectory(box_width, box_height, batch_size, other_positions=traj_other.get('position'), other_agent = False)
            
            # also save landmarks and distances from other agent to landmarks
            other_agent_cues = self.get_distances_from_landmarks(traj_other.get('position'), landmarks_batches)
            other_agent_cues = other_agent_cues[:, 2:, :] # for all target position landmarks, there are 2 extra positions for vel calculation that need to be removed
            other_agent_cues = other_agent_cues.permute(1,0,2) #-> change shape from [b,t,3] to [t,b,3] (batch_first=False)

        elif self.options.model_type == "single_agent" or self.options.model_type == "before_dual_agent":
            traj_self = self.generate_trajectory(box_width, box_height, batch_size)

        # get velocity, position, hd and angular velocity of self agent
        self_v = torch.stack([traj_self['ego_v'] * torch.cos(traj_self['target_hd']),
                            traj_self['ego_v'] * torch.sin(traj_self['target_hd'])], dim=-1).transpose(0, 1)
        self_pos = torch.stack([traj_self['target_x'], traj_self['target_y']], dim=-1).transpose(0, 1)
        self_hd = traj_self['target_hd'].transpose(0, 1)
        self_ang_vel = traj_self['ang_vel'].transpose(0, 1)

        # get encoding of intial position and place outputs (y)
        place_outputs = self.place_cells.get_activation(self_pos)
        init_pos = torch.stack([traj_self['init_x'], traj_self['init_y']], dim=-1)
        init_actv = self.place_cells.get_activation(init_pos).squeeze()
        
        if self.options.model_type == "dual_agent":       
            other_hd = other_hd.unsqueeze(-1)
            self_hd = self_hd.unsqueeze(-1)
            rel_hd = self_hd - other_hd
            distance = torch.sqrt((self_pos[:, :, 0] - other_pos[:, :, 0]) ** 2 + (self_pos[:, :, 1] - other_pos[:, :, 1]) ** 2).unsqueeze(-1)
            if self.options.task == "ego-follow":
                other_info = torch.cat([distance, rel_hd], dim=-1)                
            else:
                landmarks_flat = landmarks_t_batches.flatten(start_dim=2) # landmarks_t_batches is [T,B,3,2] -> becomes [T,B,6]
                other_info = torch.cat([other_agent_cues, landmarks_flat], dim=-1)
            inputs = (self_v, other_info, init_actv)
            return (inputs, place_outputs, self_pos, self_hd, self_ang_vel, other_pos, other_hd, other_ang_vel, distance, landmarks_batches)

        elif self.options.model_type == "before_dual_agent":
            # because no other agent has been generated yet, we just use zeros for the other_info input and pass the landmarks tensor as well
            other_agent_cues = torch.zeros(seq_len, batch_size, 3, device=self.device)
            landmarks_flat = landmarks_t_batches.flatten(start_dim=2) # landmarks_t_batches is [T,B,3,2] -> becomes [T,B,6]
            other_info = torch.cat([other_agent_cues, landmarks_flat], dim=-1)
            inputs = (self_v, other_info, init_actv)
            return (inputs, place_outputs, self_pos, self_hd, self_ang_vel, landmarks_batches)
        
        else:
            inputs = (self_v, init_actv)
            return (inputs, place_outputs, self_pos, self_hd, self_ang_vel, landmarks_batches)