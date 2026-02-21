import numpy as np
from scipy.linalg import lstsq
from .normalization import get_image_normalization_matrix, normalize_points

def compute_homography(pts1, pts2, img1_shape, img2_shape, model="Projective"):
    """
    Estimates the Homography between two point sets according to a specific motion model.
    
    Args:
        pts1 (np.ndarray): Nx2 array of points from image 1.
        pts2 (np.ndarray): Nx2 array of points from image 2.
        img1_shape (tuple): Shape of image 1.
        img2_shape (tuple): Shape of image 2.
        model (str): Motion model to fit ("Translation", "Similarity", "Affine", "Projective").
        
    Returns:
        np.ndarray: 3x3 Homography matrix mapping points from image 1 to image 2.
    """
    T1 = get_image_normalization_matrix(img1_shape)
    T2 = get_image_normalization_matrix(img2_shape)
    
    # Normalize coordinates for numerical stability
    pts1_norm = normalize_points(pts1, T1)
    pts2_norm = normalize_points(pts2, T2)
    
    N = pts1_norm.shape[0]
    
    if model == "Translation":
        Q = np.zeros((2*N, 2), dtype=np.float64)
        Q[::2, 0] = 1.0    
        Q[1::2, 1] = 1.0   

        b = np.zeros((2*N), dtype=np.float64)
        b[::2] = pts2_norm[:, 0] - pts1_norm[:, 0]   
        b[1::2] = pts2_norm[:, 1] - pts1_norm[:, 1] 

        x, _, _, _ = lstsq(Q, b)
        tx, ty = np.squeeze(x)
        A = np.eye(3)
        A[:2, 2] = [tx, ty]

    elif model == "Similarity":
        Q = np.zeros((2*N, 4), dtype=np.float64)
        Q[::2, 2] = 1.0
        Q[1::2, 3] = 1.0 
        for i in range(N):
            u1, v1 = pts1_norm[i, 0], pts1_norm[i, 1]
            Q[2*i, 0] = u1
            Q[2*i, 1] = -v1
            Q[2*i+1, 0] = v1
            Q[2*i+1, 1] = u1
            
        b = np.zeros((2*N), dtype=np.float64)
        b[::2] = pts2_norm[:, 0]
        b[1::2] = pts2_norm[:, 1]
        
        x, _, _, _ = lstsq(Q, b)
        a_val, b_val, tx, ty = np.squeeze(x)
        A = np.array([
            [a_val, -b_val, tx],
            [b_val,  a_val, ty],
            [0,      0,     1]
        ])

    elif model == "Affine":
        Q = np.zeros((2*N, 6), dtype=np.float64)
        for i in range(N):
            u1, v1 = pts1_norm[i, 0], pts1_norm[i, 1]
            Q[2*i, 0] = u1
            Q[2*i, 1] = v1
            Q[2*i, 2] = 1.0
            Q[2*i+1, 3] = u1
            Q[2*i+1, 4] = v1
            Q[2*i+1, 5] = 1.0
            
        b = np.zeros((2*N), dtype=np.float64)
        b[::2] = pts2_norm[:, 0]
        b[1::2] = pts2_norm[:, 1]
        
        x, _, _, _ = lstsq(Q, b)
        a11, a12, tx, a21, a22, ty = np.squeeze(x)
        A = np.array([
            [a11, a12, tx],
            [a21, a22, ty],
            [0,   0,   1]
        ])

    elif model == "Projective":
        Q = np.zeros((2*N, 8), dtype=np.float64)
        for i in range(N):
            u1, v1 = pts1_norm[i, 0], pts1_norm[i, 1]
            u2, v2 = pts2_norm[i, 0], pts2_norm[i, 1]
            
            Q[2*i, 0] = u1
            Q[2*i, 1] = v1
            Q[2*i, 2] = 1.0
            Q[2*i, 6] = -u1 * u2
            Q[2*i, 7] = -v1 * u2
            
            Q[2*i+1, 3] = u1
            Q[2*i+1, 4] = v1
            Q[2*i+1, 5] = 1.0
            Q[2*i+1, 6] = -u1 * v2
            Q[2*i+1, 7] = -v1 * v2

        b = np.zeros((2*N), dtype=np.float64)
        b[::2] = pts2_norm[:, 0]
        b[1::2] = pts2_norm[:, 1]

        x, _, _, _ = lstsq(Q, b)
        a11, a12, tx, a21, a22, ty, a31, a32 = np.squeeze(x)
        A = np.array([
            [a11, a12, tx],
            [a21, a22, ty],
            [a31, a32, 1]
        ])
    else:
        raise ValueError(f"Invalid model constraint provided: {model}")

    # Denormalize Homography to operate on original image coordinates
    H = np.linalg.inv(T2) @ A @ T1
    return H

def calculate_projection_error(H, pts1, pts2):
    """
    Computes Euclidean distance error between projected pts1 and actual pts2.
    """
    N = pts1.shape[0]
    pts1_hom = np.hstack([pts1, np.ones((N, 1))]).T
    
    pts2_proj_hom = H @ pts1_hom
    pts2_proj = pts2_proj_hom[:2, :] / pts2_proj_hom[2:3, :]
    
    error_vector = np.linalg.norm(pts2_proj.T - pts2, axis=1)
    return error_vector
