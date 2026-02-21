import numpy as np
import math
from .homography import compute_homography, calculate_projection_error

def ransac_homography(pts1, pts2, img1_shape, img2_shape, model="Projective", threshold=10.0, confidence=0.98, outlier_ratio=0.5):
    """
    Robustly estimates Homography using the RANSAC algorithm to tolerate gross outliers.
    
    Args:
        pts1 (np.ndarray): Nx2 matched points from image 1.
        pts2 (np.ndarray): Nx2 matched points from image 2.
        img1_shape (tuple): Dimensions of image 1.
        img2_shape (tuple): Dimensions of image 2.
        model (str): Motion model to fit ("Translation", "Similarity", "Affine", "Projective").
        threshold (float): Inlier projection error threshold in pixels.
        confidence (float): Desired probability of finding a clean sample.
        outlier_ratio (float): Expected ratio of outliers in the data.
        
    Returns:
        tuple: (H_best, inliers1, inliers2)
    """
    num_matches = pts1.shape[0]
    
    dof_map = {
        "Translation": 2,
        "Similarity": 4,
        "Affine": 6,
        "Projective": 8
    }
    
    if model not in dof_map:
        raise ValueError(f"Invalid model: {model}")
        
    num_samples = dof_map[model] // 2
    
    if num_samples > num_matches:
        return None, None, None
        
    best_inlier_idxs = []
    best_consensus_percent = 0.0
    
    # Calculate number of iterations required
    if outlier_ratio >= 1.0:
        outlier_ratio = 0.99
    
    num_iter = abs(math.log(1 - confidence) / (math.log(1 - (1 - outlier_ratio)**num_samples) + 1e-6))
    num_iter = int(max(1, num_iter))
    
    for _ in range(num_iter):
        rand_indices = np.random.choice(num_matches, num_samples, replace=False)
        
        # Estimate homography on minimal sample
        H = compute_homography(pts1[rand_indices], pts2[rand_indices], img1_shape, img2_shape, model)
        
        if np.any(np.isnan(H)):
            continue
            
        # Calculate projection errors to identify inliers
        errors = calculate_projection_error(H, pts1, pts2)
        
        inlier_idxs = np.where(errors < threshold)[0]
        consensus_percent = len(inlier_idxs) / float(num_matches)
        
        if consensus_percent > best_consensus_percent:
            best_consensus_percent = consensus_percent
            best_inlier_idxs = inlier_idxs
            
        if consensus_percent >= confidence:
            break
            
    if len(best_inlier_idxs) == 0:
        return None, None, None
        
    # Recompute homography rigorously using all identified inliers
    inliers1 = pts1[best_inlier_idxs]
    inliers2 = pts2[best_inlier_idxs]
    H_best = compute_homography(inliers1, inliers2, img1_shape, img2_shape, model)
    
    return H_best, inliers1, inliers2
