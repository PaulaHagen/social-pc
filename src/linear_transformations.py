import torch

def rotation(landmarks, theta):
    """
    Rotates a set of 2D coordinates counter-clockwise by theta degrees.

    Args:
        landmarks (tensor): coordinates of shape (..., 2)
        theta (int): in degrees

    Returns:
        rotated_landmarks (tensor): rotated tensor of the same shape
    """
    theta_rad = torch.deg2rad(torch.as_tensor(theta, device=landmarks.device, dtype=landmarks.dtype))

    # rotation matrix to rotate theta degrees ccw
    R = torch.stack([
        torch.stack([torch.cos(theta_rad), -torch.sin(theta_rad)]),
        torch.stack([torch.sin(theta_rad),  torch.cos(theta_rad)])
    ])  # shape (2, 2)

    return landmarks @ R.T # like matmul


def rotation_one(landmarks, theta, lm_to_rotate):
    """
    Rotates only one of the landmarks, which are a set of 2D coordinates counter-clockwise. Rotation by theta degrees.

    Args:
        landmarks (tensor): coordinates of shape (..., 2)
        theta (int): in degrees
        lm_to_rotate (int): idx of landmark to rotate

    Returns:
        rotated_landmarks (tensor): rotated tensor of the same shape
    """
    if lm_to_rotate == None:
        return landmarks
    
    else:
        theta_rad = torch.deg2rad(torch.as_tensor(theta, device=landmarks.device, dtype=landmarks.dtype))

        # rotation matrix to rotate theta degrees ccw
        R = torch.stack([
            torch.stack([torch.cos(theta_rad), -torch.sin(theta_rad)]),
            torch.stack([torch.sin(theta_rad),  torch.cos(theta_rad)])
        ])  # shape (2, 2)

        # Rotate only the selected landmark
        rotated_landmarks = landmarks.clone()
        rotated_landmarks[lm_to_rotate] = landmarks[lm_to_rotate] @ R.T

        return rotated_landmarks


def shear(landmarks, k, direction="vertical"):
    """
    Applies a shear transformation on a set of 2D coordinates by factor k.
    
    Args:
        landmarks (tensor): coordinates of shape (..., 2)
        k (float): scalar
        direction (str): ('vertical' or 'horizontal')

    Returns:
        (tensor): "sheared" tensor of the same shape
    """
    k = torch.as_tensor(k, device=landmarks.device)

    # shear matrix vertical
    if direction == "vertical":
        S = torch.stack([
            torch.stack([torch.tensor(1.0), torch.tensor(0.0)]),
            torch.stack([k,  torch.tensor(1.0)])
        ])  # shape (2, 2)
    elif direction == 'horizontal':
        S = torch.stack([
            torch.stack([torch.tensor(1.0), k]),
            torch.stack([torch.tensor(0.0),  torch.tensor(1.0)])
        ])  # shape (2, 2)
    else:
        print('Direction must be vertical or horizontal.')

    return landmarks @ S.T # like matmul


def reflection(landmarks, axis="x"):
    """
    Applies a reflection transformation on a set of 2D coordinates by either axis x or y.

    Args:
        landmarks (tensor): coordinates of shape (..., 2)
        axis (str): ('x' or 'y')

    Returns:
        (tensor): reflected tensor of the same shape
    """
    # reflection across the x-axis (y gets mirrored)
    if axis == "x":
        R = torch.stack([
            torch.stack([torch.tensor(1.0), torch.tensor(0.0)]),
            torch.stack([torch.tensor(0.0),  torch.tensor(-1.0)])
        ])  # shape (2, 2)
    # reflection across the y-axis (x gets mirrored)
    elif axis == 'y':
        R = torch.stack([
            torch.stack([torch.tensor(-1.0), torch.tensor(0.0)]),
            torch.stack([torch.tensor(0.0),  torch.tensor(1.0)])
        ])  # shape (2, 2)
    else:
        print('Direction must be vertical or horizontal.')

    return landmarks @ R.T # like matmul


def scaling(landmarks, k):
    """
    Scales a set of 2D coordinates by k (k<=1).

    Args:
        landmarks (tensor): coordinates of shape (..., 2)
        k (float): scalar

    Returns:
        (tensor): scaled tensor of the same shape
    """
    k = torch.as_tensor(k, device=landmarks.device)

    # scale matrix
    S = torch.stack([
        torch.stack([k, torch.tensor(0.0)]),
        torch.stack([torch.tensor(0.0), k])
    ])  # shape (2, 2)

    return landmarks @ S.T # like matmul


def permutation(landmarks):
    """
    Applies a permutation on a set of 2D coordinates (x-y swap).

    Args:
        landmarks (tensor): coordinates of shape (..., 2)

    Returns:
        (tensor): permuted tensor of the same shape
    """
    P = torch.stack([
        torch.stack([torch.tensor(0.0), torch.tensor(1.0)]),
        torch.stack([torch.tensor(1.0),  torch.tensor(0.0)])
    ])  # shape (2, 2)

    return landmarks @ P.T # like matmul