import numpy as np

def get_image_normalization_matrix(image_shape):
    """
    Computes a normalization matrix based on image dimensions for numerical stability.
    
    Args:
        image_shape (tuple): Shape of the image (height, width).
        
    Returns:
        numpy.ndarray: 3x3 normalization matrix.
    """
    h, w = image_shape[:2]
    tx_norm = w / 2.0
    ty_norm = h / 2.0
    scale = max(h, w) / 2.0

    T = np.array([
        [1/scale, 0, -tx_norm/scale],
        [0, 1/scale, -ty_norm/scale],
        [0, 0, 1]
    ], dtype=np.float64)
    return T

def normalize_points(pts, T):
    """
    Applies a normalization matrix to a set of 2D points.
    
    Args:
        pts (numpy.ndarray): Nx2 array of points.
        T (numpy.ndarray): 3x3 normalization matrix.
        
    Returns:
        numpy.ndarray: Normalized Nx2 array of points.
    """
    N = pts.shape[0]
    pts_hom = np.hstack([pts, np.ones((N, 1))])
    pts_norm = (T @ pts_hom.T).T 
    return pts_norm[:, :2]
