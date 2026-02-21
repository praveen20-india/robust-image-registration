import os
import cv2
import argparse
import numpy as np

from feature_detection import extract_sift_features
from matching import match_features, draw_associations
from ransac import ransac_homography

def show_warped_images(img1, img2, H):
    """
    Warps img2 into img1's frame using Homography H and overlays them.
    (img1 is mapped to the red channel, the warped img2 to the green channel)
    """
    h1, w1 = img1.shape
    h2, w2 = img2.shape
    
    out_size = (w1, h1)
    warped_img2 = cv2.warpPerspective(img2, H, out_size)
    
    composite = np.zeros((h1, w1, 3), dtype=np.uint8)
    composite[:, :, 2] = img1  # Red channel
    composite[:, :, 1] = warped_img2  # Green channel
    
    return composite

def run_pipeline(img1_path, img2_path, model="Projective", dist_ratio=0.8):
    print(f"Loading {img1_path} and {img2_path}...")
    img1 = cv2.imread(img1_path, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img2_path, cv2.IMREAD_GRAYSCALE)
    
    if img1 is None or img2 is None:
        raise FileNotFoundError("Could not read one or both provided image paths.")
        
    print("1. Extracting SIFT features...")
    kpts1, descs1 = extract_sift_features(img1)
    kpts2, descs2 = extract_sift_features(img2)
    print(f"   Image 1: {len(kpts1)} features")
    print(f"   Image 2: {len(kpts2)} features")
    
    print("2. Matching features using NNDR...")
    pts1, pts2 = match_features(kpts1, descs1, kpts2, descs2, dist_ratio=dist_ratio)
    print(f"   Found {pts1.shape[0]} initial matches (includes outliers).")
    
    print(f"3. Estimating {model} motion model using RANSAC...")
    H_best, inliers1, inliers2 = ransac_homography(
        pts1, pts2, img1.shape, img2.shape, 
        model=model, threshold=10.0, confidence=0.98, outlier_ratio=0.7
    )
    
    if H_best is None:
        print("   Registration failed. Could not find a valid set of inliers.")
        return
        
    print(f"   Found {inliers1.shape[0]} inliers.")
    print("   Final Homography:")
    print(H_best)
    
    print("4. Registering Images...")
    registered_img = show_warped_images(img1, img2, H_best)
    
    output_path = "registration_result.png"
    cv2.imwrite(output_path, registered_img)
    print(f"   Registered image saved to {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Robust Image Registration Pipeline")
    parser.add_argument("--img1", type=str, required=True, help="Path to reference image.")
    parser.add_argument("--img2", type=str, required=True, help="Path to target image.")
    parser.add_argument("--model", type=str, default="Projective", help="Motion model (Translation, Similarity, Affine, Projective)")
    parser.add_argument("--ratio", type=float, default=0.8, help="Distance ratio for Lowe's NNDR test")
    
    args = parser.parse_args()
    
    run_pipeline(args.img1, args.img2, model=args.model, dist_ratio=args.ratio)
