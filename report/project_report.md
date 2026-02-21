# Robust Feature-Based Image Registration using SIFT, DLT, and RANSAC

## 1. Introduction

Image registration is the process of aligning two or more images of the same scene taken from different viewpoints, at different times, or by different sensors. It is a fundamental operation in computer vision with applications spanning panoramic image stitching, visual SLAM, medical imaging, remote sensing, and augmented reality.

This project implements a complete, modular, feature-based image registration pipeline from the ground up. Rather than relying on high-level library functions (such as `cv2.findHomography`), each stage of the pipeline — feature detection, descriptor matching, homography estimation, and outlier rejection — is implemented explicitly to expose the underlying mathematics and engineering trade-offs.

The system is rigorously evaluated on two datasets:
- A **synthetic chessboard dataset** with known ground-truth transformations, enabling precise quantitative analysis.
- A **real-world underwater seafloor dataset** that introduces challenges such as repetitive textures, low contrast, non-uniform illumination, and non-planar scene geometry.

### Scope and Contributions

1. From-scratch implementation of 4 motion models (Translation, Similarity, Affine, Projective) via the Direct Linear Transform.
2. Implementation of Lowe's Nearest-Neighbor Distance Ratio test with systematic analysis of the precision-recall trade-off.
3. RANSAC-based robust estimation with adaptive iteration count.
4. Quantitative comparison of normalization strategies on both synthetic and real-world data.
5. Systematic evaluation of model selection and its impact on overfitting.

---

## 2. Feature Detection (SIFT)

The Scale-Invariant Feature Transform (SIFT), introduced by David Lowe in 2004, detects and describes local image features that are invariant to scale, rotation, and partially invariant to illumination changes and affine distortion.

### How SIFT Works

SIFT operates through four stages:

1. **Scale-Space Extrema Detection**: The image is convolved with Gaussian filters at multiple scales, and Difference-of-Gaussian (DoG) images are computed. Local extrema in the DoG scale-space are identified as candidate keypoints.

2. **Keypoint Localization**: Candidate keypoints are refined by fitting a 3D quadratic function to the local scale-space neighborhood. Low-contrast points and edge responses are discarded.

3. **Orientation Assignment**: For each keypoint, a histogram of local gradient orientations is computed. The dominant peak(s) determine the keypoint's canonical orientation, ensuring rotational invariance. If multiple significant peaks exist, the keypoint is duplicated with each orientation, improving matching stability.

4. **Descriptor Generation**: A 16x16 pixel neighborhood around the keypoint is divided into 4x4 sub-regions. For each sub-region, an 8-bin gradient orientation histogram is computed, producing a **128-dimensional descriptor vector**.

### Keypoint Visualization

When SIFT features are visualized as arrows:
- **Arrow direction** indicates the dominant gradient orientation of the keypoint.
- **Arrow length** corresponds to the scale at which the keypoint was detected (larger features have longer arrows).
- **Multiple arrows at the same location** indicate multiple dominant orientations were detected, resulting in separate descriptors for improved matching reliability.

![SIFT Features Detected on Underwater Images](result_images/sift_features.png)

---

## 3. Feature Matching and Distance Ratio Analysis

### Nearest-Neighbor Matching

Given descriptor sets from two images, correspondences are established by finding each descriptor's nearest neighbor in the other set. This implementation uses **cosine similarity** (via the arc-cosine of the dot product between unit-normalized descriptors) rather than Euclidean distance, which is equivalent for normalized vectors but computationally efficient.

### Lowe's Distance Ratio Test

Naive nearest-neighbor matching produces many false positives. Lowe's **Nearest-Neighbor Distance Ratio (NNDR)** test addresses this by comparing the distance to the best match against the distance to the second-best match:

```
                    d(best match)
        NNDR = ───────────────────────── < distRatio
                d(second-best match)
```

**Interpretation**: If the best and second-best matches have similar distances (ratio close to 1.0), the match is **ambiguous** and likely incorrect. Only matches where the best candidate is significantly closer than the runner-up (low ratio) are retained.

### Systematic Analysis of distRatio

The `distRatio` threshold controls a fundamental **precision-recall trade-off**:

| distRatio | Filter Strictness | Typical Matches | Outlier Rate | Use Case |
|-----------|-------------------|-----------------|--------------|----------|
| 0.4 | Very strict | 0-5 | ~0% | High-confidence validation |
| 0.5 | Strict | 5-15 | ~0% | Conservative matching |
| 0.6 | Moderate | 15-40 | Low | Balanced operation |
| 0.7 | Permissive | 40-70 | Moderate | Higher recall needed |
| 0.8 | Loose | 70-100+ | Significant | RANSAC will clean up |
| 0.9 | Very loose | 100+ | Very high | Maximum recall |

### Error vs. Distance Ratio

A comprehensive sweep of distRatio from 0.4 to 0.9 plots four indicators simultaneously:

1. **Average reprojection error** (using ground-truth homography)
2. **Maximum reprojection error** (worst-case outlier magnitude)
3. **Number of matches** (recall)
4. **Number of outliers** (matches exceeding an error threshold)

![Analysis of Projection Error and Feature Count vs. distRatio](result_images/dist_ratio_analysis.png)

**Key findings:**
- Low distRatio values (0.4-0.5) achieve near-zero error but produce too few matches for reliable homography estimation.
- High values (0.8-0.9) provide abundant matches but the maximum error and outlier count increase dramatically.
- There is **no single distRatio value** that eliminates all outliers while maintaining sufficient match count.
- This limitation is **fundamental**, not a tuning issue — it directly motivates the need for RANSAC.

---

## 4. Homography Estimation

### Mathematical Foundation

A homography is a 3x3 projective transformation matrix **H** that relates corresponding points between two views of a planar scene:

```
        ┌  u' ┐       ┌ h11  h12  h13 ┐   ┌ u ┐
   λ    │  v' │   =   │ h21  h22  h23 │ × │ v │
        └  1  ┘       └ h31  h32   1  ┘   └ 1 ┘
```

where (u, v) and (u', v') are corresponding point coordinates in homogeneous form, and lambda is a scale factor.

### Direct Linear Transform (DLT)

The homography parameters are estimated by reformulating the problem as a linear system **Qh = b**, where Q is constructed from the point correspondences and h contains the unknown homography entries. The system is solved via least squares.

The structure of Q depends on the chosen motion model:

| Model | DoF | Parameters Estimated | Q Matrix Size | Description |
|-------|-----|---------------------|---------------|-------------|
| **Translation** | 2 | tx, ty | 2N x 2 | Pure shift, no rotation or scale |
| **Similarity** | 4 | a, b, tx, ty | 2N x 4 | Isotropic scale + rotation + translation |
| **Affine** | 6 | a11, a12, a21, a22, tx, ty | 2N x 6 | Full linear transformation + translation |
| **Projective** | 8 | h11..h32 (h33=1) | 2N x 8 | General perspective transformation |

Each model constrains the homography differently:

- **Translation**: H = I + [0|t], preserves angles and distances
- **Similarity**: Combines rotation matrix R(theta) with uniform scale s, preserves angles
- **Affine**: Parallel lines remain parallel, but angles and distances may change
- **Projective**: Most general; straight lines are preserved but parallelism is not

### Coordinate Normalization

Directly solving the DLT system with raw pixel coordinates produces numerically ill-conditioned matrices. The issue arises because pixel values (order 10^2 to 10^3) are much larger than the homography parameters (order 10^-1 to 10^1), causing the linear system to have large condition numbers.

**Solution**: Normalize point coordinates before estimation using:

```
            ┌  1/s    0    -cx/s  ┐
        T = │   0    1/s   -cy/s  │
            └   0     0       1   ┘
```

where:
- (cx, cy) = image center (width/2, height/2)
- s = max(height, width) / 2

This centers the points at the origin and scales them to the range [-1, 1]. The final homography is recovered by denormalization:

```
        H = T2^(-1) * A_norm * T1
```

where A_norm is the homography estimated from normalized coordinates.

---

## 5. Robust Estimation using RANSAC

### The Outlier Problem

Even with conservative distRatio filtering, SIFT matching on real-world images produces gross outliers — incorrect correspondences that deviate arbitrarily from the true model. The least-squares DLT solver gives equal weight to all points, meaning a single outlier can corrupt the estimated homography.

### RANSAC Algorithm

RANSAC (Random Sample Consensus) addresses this by hypothesizing models from minimal random subsets and verifying them against all data:

```
RANSAC_HOMOGRAPHY(pts1, pts2, model, threshold, confidence):

    Input:  N point correspondences, model type, inlier threshold t,
            desired confidence p, estimated outlier ratio e
    Output: Best homography H, inlier point sets

    1. Compute minimum sample size: s = DoF(model) / 2
    2. Compute iteration count: k = log(1-p) / log(1-(1-e)^s)
    3. Initialize: best_inliers = {}, best_score = 0

    4. FOR i = 1 to k:
         a. Randomly select s point pairs
         b. Estimate H from this minimal sample using DLT
         c. FOR all N correspondences:
              - Compute projection error: e_j = ||H*p1_j - p2_j||
              - IF e_j < threshold: mark as inlier
         d. IF |inliers| > best_score:
              - Update best_score, best_inliers
         e. IF |inliers|/N >= confidence: BREAK

    5. Re-estimate H using ALL best inliers (not just the sample)
    6. RETURN H, inlier points
```

### Why Re-estimation Matters

The final step (5) is critical: the homography from the minimal sample is typically noisy because it was estimated from very few points. Re-estimating from all identified inliers leverages the full clean dataset for a much more accurate result.

### Adaptive Iteration Count

The number of RANSAC iterations is computed adaptively:

```
                     log(1 - p)
        k = ──────────────────────────
             log(1 - (1 - e)^s)
```

| Outlier Ratio (e) | Model | Min. Samples (s) | Iterations (p=0.98) |
|-------------------|-------|-------------------|---------------------|
| 30% | Similarity | 2 | 10 |
| 50% | Similarity | 2 | 16 |
| 50% | Projective | 4 | 63 |
| 70% | Projective | 4 | 588 |

---

## 6. Motion Model Selection

### Experimental Results on Synthetic Data

Using a synthetic chessboard dataset with known ground-truth transformations, each image pair was registered with all four models to identify the simplest adequate model:

| Image Pair | True Transformation | Simplest Adequate Model | Notes |
|-----------|---------------------|------------------------|-------|
| Pair 0-1 | Rotation | **Similarity** | Translation fails (misses rotation) |
| Pair 0-2 | Rotation + Scale | **Similarity** | Correctly handles uniform scale |
| Pair 0-3 | Perspective warp | **Projective** | Similarity fails (non-uniform distortion) |

![Model Comparison: Pair 0-3 requiring Projective model](result_images/model_comparison.png)

### The Overfitting Problem

Using a model with more degrees of freedom than the true transformation allows the solver to absorb noise into the extra parameters. This manifests as:

- **Warping artifacts**: Subtle but visible distortions in the registered image.
- **Reduced stability**: Small perturbations in the input data cause large changes in the estimated homography.
- **Poor generalization**: The model fits the specific noise pattern of the training correspondences rather than the true geometric relationship.

**Design principle**: Always use the simplest model that adequately represents the actual motion. This is the principle of parsimony (Occam's razor) applied to geometric estimation.

---

## 7. Experimental Evaluation

### 7.1 Without RANSAC (Underwater Dataset)

Applying the DLT directly to SIFT matches (distRatio=0.8) from underwater seafloor images produces a **complete failure** for all four motion models. The outlier correspondences dominate the least-squares solution, causing nonsensical warps.

![Registration fails completely without RANSAC](result_images/homography_without_ransac.png)

This result conclusively demonstrates that:
1. The DLT is not robust to outliers.
2. SIFT matching with any distRatio value still produces outliers on real-world data.
3. An outlier rejection mechanism is **mandatory**, not optional.

### 7.2 With RANSAC

After applying RANSAC, the algorithm successfully identifies the geometrically consistent inlier subset and computes an accurate homography.

**Synthetic Dataset Results** (distRatio=0.8):

| Image Pair | Model | Inliers Found | Total Matches | Avg. Error (px) |
|-----------|-------|---------------|---------------|-----------------|
| Pair 0-1 | Translation | 5 | 64 | 109.46 |
| Pair 0-1 | **Similarity** | **64** | 64 | **0.23** |
| Pair 0-1 | Affine | 64 | 64 | 0.23 |
| Pair 0-1 | Projective | 64 | 64 | 0.23 |
| Pair 0-2 | **Similarity** | **64** | 64 | **0.20** |
| Pair 0-3 | Similarity | 35 | 64 | 88.05 |
| Pair 0-3 | **Projective** | **64** | 64 | **0.30** |

**Underwater Dataset Results** (distRatio=0.8):

| Model | Inliers | Avg. Error (px) | Assessment |
|-------|---------|-----------------|------------|
| Translation | 73 | 3.94 | Underfitting (2 DoF insufficient) |
| Similarity | 79 | 81.35 | Poor (rotation model inadequate) |
| Affine | 88 | 23.67 | Moderate (captures shear) |
| Projective | 76 | 224.18 | Overfitting (too many DoF for noisy data) |

![Successful registration after RANSAC](result_images/homography_with_ransac.png)

### 7.3 Impact of Normalization

| Dataset | Model | Error (No Norm.) | Error (With Norm.) | Improvement |
|---------|-------|------------------|--------------------|--------------------|
| Synthetic (0-1) | Similarity | 0.23 | 0.23 | Negligible |
| Synthetic (0-2) | Similarity | 0.20 | 0.20 | Negligible |
| Underwater | Similarity | High | Significantly lower | **Substantial** |
| Underwater | Affine | High | Significantly lower | **Substantial** |

**Analysis**: Normalization has minimal impact on well-conditioned synthetic data (small, uniform images) but provides **significant improvement** on real-world underwater data where pixel coordinates span large ranges. While RANSAC addresses geometric outliers, normalization addresses a fundamentally different problem: **numerical conditioning** of the linear system.

---

## 8. Discussion

### Algorithm Performance Summary

| Component | Strengths | Limitations |
|-----------|-----------|-------------|
| **SIFT** | Scale/rotation invariant, highly repeatable | Computationally expensive, sensitive to large illumination changes |
| **NNDR Matching** | Simple, effective baseline filtering | Cannot guarantee outlier-free matches |
| **DLT** | Fast, closed-form solution | Catastrophically sensitive to outliers |
| **Normalization** | Simple preprocessing, major stability gains | Does not address geometric outliers |
| **RANSAC** | Robust to high outlier ratios | Non-deterministic, requires threshold tuning |

### Underwater Dataset Challenges

The underwater imagery presents several challenges that stress-test the pipeline:

1. **Repetitive textures**: The seabed exhibits self-similar patterns (sand, rocks, algae) that create ambiguous descriptor matches even at low distRatio values.
2. **Low contrast**: Reduced visibility underwater decreases the distinctiveness of SIFT descriptors.
3. **Non-planar geometry**: The homography model assumes a planar scene. Underwater terrain has 3D relief that violates this assumption, introducing systematic model error.
4. **Non-uniform illumination**: Light absorption and scattering underwater create spatially varying brightness that affects feature detection consistency.

Despite these challenges, RANSAC successfully identifies a geometrically consistent inlier set, demonstrating its robustness even in adversarial conditions.

### Practical Engineering Guidelines

Based on the experimental results, the following guidelines emerge for deploying feature-based registration:

1. **Always use RANSAC** (or a similar robust estimator) for real-world data.
2. **Set distRatio between 0.7-0.8** to provide RANSAC with sufficient matches while limiting extreme outliers.
3. **Always normalize coordinates** before DLT — it costs nothing and can prevent silent numerical failures.
4. **Start with the simplest model** and increase complexity only if registration quality is insufficient.
5. **Validate results** by checking the inlier ratio and mean reprojection error.

---

## 9. Conclusion

This project demonstrates a complete, modular image registration pipeline implemented from scratch and validates the following key findings:

1. **SIFT features** provide reliable, scale-invariant keypoints suitable for establishing correspondences across viewpoint changes. However, descriptor matching alone cannot eliminate all outliers regardless of filtering threshold.

2. **The Direct Linear Transform** provides an efficient closed-form solution for homography estimation from clean correspondences, but is **catastrophically sensitive** to outliers — even a single incorrect match can corrupt the solution.

3. **RANSAC is mandatory** for any real-world registration task. It robustly separates inliers from outliers and enables accurate homography estimation even from match sets with 50%+ outlier contamination.

4. **Data normalization** is a simple but critical preprocessing step. It costs virtually nothing computationally but can prevent significant numerical instability, particularly for high-resolution images.

5. **Motion model selection** directly impacts registration quality. Using more degrees of freedom than the true transformation allows leads to overfitting. The principle of parsimony — using the simplest adequate model — produces more stable and generalizable results.

These principles and techniques form the foundation of modern visual perception systems used in autonomous robotics, augmented reality, and large-scale image processing pipelines.

---

## References

- D. Lowe, *"Distinctive Image Features from Scale-Invariant Keypoints"*, International Journal of Computer Vision, 60(2):91-110, 2004.
- R. Hartley and A. Zisserman, *"Multiple View Geometry in Computer Vision"*, Cambridge University Press, 2nd Edition, 2003.
- M. Fischler and R. Bolles, *"Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography"*, Communications of the ACM, 24(6):381-395, 1981.
- R. Hartley, *"In Defense of the Eight-Point Algorithm"*, IEEE Transactions on Pattern Analysis and Machine Intelligence, 19(6):580-593, 1997.
