import numpy as np
import cv2

def match_features(kpts1, descs1, kpts2, descs2, dist_ratio=0.8):
    """
    Matches SIFT descriptors using Lowe's distance ratio test.
    Computes cosine similarity instead of Euclidean distance for efficiency.
    
    Args:
        kpts1, descs1: Keypoints and descriptors from the first image.
        kpts2, descs2: Keypoints and descriptors from the second image.
        dist_ratio: Threshold for Lowe's ratio test.
        
    Returns:
        tuple: (pts1, pts2) Matching point coordinates.
    """
    # Normalize descriptors to unit vectors
    descs1_norm = descs1 / np.linalg.norm(descs1, axis=1)[:, np.newaxis]
    descs2_norm = descs2 / np.linalg.norm(descs2, axis=1)[:, np.newaxis]

    pts1 = []
    pts2 = []
    
    # Calculate cosine similarity matrix
    similarity = descs1_norm @ descs2_norm.T
    
    # Clip to avoid numerical issues with arccos
    similarity = np.clip(similarity, -1.0, 1.0)
    angles = np.arccos(similarity)
    
    for i in range(descs1.shape[0]):
        # Sort angles for current descriptor
        sorted_indices = np.argsort(angles[i])
        sorted_angles = angles[i, sorted_indices]
        
        # Lowe's ratio test
        if sorted_angles[0] < dist_ratio * sorted_angles[1]:
            pts1.append(kpts1[i].pt)
            pts2.append(kpts2[sorted_indices[0]].pt)
            
    return np.array(pts1), np.array(pts2)

def draw_associations(img1, img2, pts1, pts2):
    """
    Visualizes matched feature points between two images side by side.
    """
    kpts1 = [cv2.KeyPoint(x, y, 1) for x, y in pts1]
    kpts2 = [cv2.KeyPoint(x, y, 1) for x, y in pts2]
    matches = [cv2.DMatch(i, i, 0.0) for i in range(len(pts1))]
    
    img_matches = cv2.drawMatches(
        img1.astype(np.uint8), kpts1, 
        img2.astype(np.uint8), kpts2, 
        matches, None, 
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    return img_matches
