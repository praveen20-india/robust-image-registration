<h1 align="center">Robust Image Registration with SIFT and RANSAC</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.x-green?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/NumPy-1.21%2B-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/License-MIT-yellow" alt="License">
</p>

<p align="center">
  A from-scratch implementation of a robust, feature-based image registration pipeline.<br>
  Combines <b>SIFT</b> feature detection, <b>Nearest-Neighbor Distance Ratio</b> matching,<br>
  <b>Direct Linear Transform</b> homography estimation, and <b>RANSAC</b> outlier rejection.
</p>

---

## Motivation

Aligning two images of the same scene — taken from different viewpoints, at different times, or under varying conditions — is one of the most fundamental operations in computer vision. This project builds the entire registration pipeline **from scratch** (no `cv2.findHomography` shortcuts), providing deep insight into the mathematics and engineering behind:

- How scale-invariant features are matched across images
- Why naive linear solvers fail with noisy real-world data
- How RANSAC rescues the estimation by rejecting outliers
- Why coordinate normalization is critical for numerical stability

The system is evaluated on both **synthetic datasets** (with known ground truth) and **real-world underwater imagery** (with challenging conditions like repetitive textures and non-planar geometry).

---

## Pipeline Architecture

```
┌─────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌───────────────┐    ┌──────────────┐
│   Input      │    │   SIFT Feature   │    │   NNDR Feature   │    │   RANSAC +    │    │  Registered  │
│   Image      │───>│   Detection      │───>│   Matching       │───>│   DLT Solve   │───>│  Output      │
│   Pair       │    │                  │    │                  │    │               │    │              │
└─────────────┘    └──────────────────┘    └─────────────────┘    └───────────────┘    └──────────────┘
                    128-D descriptors        Lowe's ratio test       Robust H est.       Perspective warp
                    per keypoint             filters ambiguous       ignores outliers     via homography
                                             matches
```

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | `feature_detection.py` | Extracts SIFT keypoints and 128-dimensional descriptors |
| 2 | `matching.py` | Cosine-similarity matching with Lowe's distance ratio test |
| 3 | `normalization.py` | Centers and scales point coordinates for numerical stability |
| 4 | `homography.py` | Solves for H via DLT across 4 motion models (2-8 DoF) |
| 5 | `ransac.py` | Iterative inlier consensus to reject outlier matches |
| 6 | `main.py` | End-to-end CLI pipeline combining all modules |

---

## Supported Motion Models

The pipeline supports four motion models with increasing complexity:

| Model | Degrees of Freedom | Min. Point Pairs | Transformation |
|-------|--------------------|-------------------|----------------|
| **Translation** | 2 | 1 | Horizontal/vertical shift |
| **Similarity** | 4 | 2 | Rotation + uniform scale + translation |
| **Affine** | 6 | 3 | Rotation + non-uniform scale + shear + translation |
| **Projective** | 8 | 4 | Full perspective (general planar homography) |

Choosing the simplest model that adequately represents the true motion prevents overfitting and produces more stable estimates.

---

## Experimental Results

### SIFT Feature Detection

Scale-invariant keypoints detected on underwater seafloor images. Arrow direction indicates dominant gradient orientation; arrow length indicates detection scale.

<p align="center">
  <img src="report/result_images/sift_features.png" alt="SIFT Features" width="700">
</p>

### Distance Ratio Trade-off Analysis

Sweeping `distRatio` from 0.4 to 0.9 reveals the fundamental precision-recall trade-off. No single threshold can simultaneously maximize correct matches and eliminate all outliers — motivating the need for RANSAC.

<p align="center">
  <img src="report/result_images/dist_ratio_analysis.png" alt="Distance Ratio Analysis" width="700">
</p>

### Registration Without RANSAC

Feeding raw SIFT matches (including outliers) directly into the DLT solver produces **completely failed** registrations for all four motion models. This demonstrates that outlier rejection is not optional.

<p align="center">
  <img src="report/result_images/homography_without_ransac.png" alt="Without RANSAC" width="700">
</p>

### Registration With RANSAC

RANSAC identifies the largest consensus set of geometrically consistent matches and recomputes the homography using only inliers. The result is dramatically improved registration.

<p align="center">
  <img src="report/result_images/homography_with_ransac.png" alt="With RANSAC" width="700">
</p>

### Motion Model Comparison

Testing all four models on synthetic data with known ground truth confirms the importance of model selection:

<p align="center">
  <img src="report/result_images/model_comparison.png" alt="Model Comparison" width="700">
</p>

### Quantitative Results (RANSAC)

**Synthetic Dataset** (clean ground truth):

| Image Pair | Best Model | Inliers | Avg. Reprojection Error |
|-----------|------------|---------|------------------------|
| Pair 0-1 | Similarity | 64 / 64 | **0.23 px** |
| Pair 0-2 | Similarity | 64 / 64 | **0.20 px** |
| Pair 0-3 | Projective | 64 / 64 | **0.30 px** |

**Underwater Dataset** (challenging real-world):

| Model | Inliers Found | Avg. Error (px) |
|-------|---------------|-----------------|
| Translation | 73 | 3.94 |
| Similarity | 79 | 81.35 |
| Affine | 88 | 23.67 |
| Projective | 76 | 224.18 |

---

## Key Insights

| Finding | Implication |
|---------|-------------|
| Ratio filtering alone cannot eliminate all outliers | A robust estimation layer (RANSAC) is always needed |
| DLT is catastrophically sensitive to outliers | Even one bad match corrupts the least-squares solution |
| RANSAC separates inliers from outliers reliably | Enables accurate estimation from heavily contaminated data |
| Higher-DoF models overfit noise | Use the simplest model that captures the true transformation |
| Coordinate normalization reduces numerical error | Prevents ill-conditioning in the DLT linear system |

---

## Mathematical Foundation

### Homography Equation

A homography **H** maps points between two image planes under a planar scene assumption:

```
        ┌         ┐   ┌            ┐   ┌     ┐
        │ λu'     │   │ h11 h12 h13│   │  u  │
        │ λv'     │ = │ h21 h22 h23│ × │  v  │
        │ λ       │   │ h31 h32  1 │   │  1  │
        └         ┘   └            ┘   └     ┘
```

### NNDR Formula

```
                    distance(best match)
        ratio = ─────────────────────────────── < distRatio
                 distance(second-best match)
```

### RANSAC Iteration Count

```
                     log(1 - p)
        N = ──────────────────────────
             log(1 - (1 - e)^s)

        p = desired confidence (e.g., 0.98)
        e = estimated outlier ratio
        s = minimum sample size for the model
```

### Normalization Matrix

```
            ┌  1/s    0    -cx/s  ┐
        T = │   0    1/s   -cy/s  │
            └   0     0       1   ┘

        (cx, cy) = image center
        s = max(height, width) / 2
```

---

## Project Structure

```
robust-image-registration/
│
├── src/
│   ├── feature_detection.py       # SIFT keypoint & descriptor extraction
│   ├── matching.py                # NNDR matching + match visualization
│   ├── normalization.py           # Point coordinate normalization
│   ├── homography.py              # DLT solver (4 models) + projection error
│   ├── ransac.py                  # RANSAC robust estimation
│   └── main.py                    # CLI pipeline script
│
├── report/
│   ├── project_report.md          # Full technical report (9 sections)
│   └── result_images/
│       ├── sift_features.png
│       ├── dist_ratio_analysis.png
│       ├── homography_without_ransac.png
│       ├── homography_with_ransac.png
│       └── model_comparison.png
│
├── results/
│   └── evaluation_summary.txt     # Quantitative evaluation tables
│
├── README.md
└── requirements.txt
```

---

## How to Run

### Installation

```bash
git clone https://github.com/yourusername/robust-image-registration.git
cd robust-image-registration
pip install -r requirements.txt
```

### Usage

```bash
cd src
python main.py --img1 /path/to/reference.jpg \
               --img2 /path/to/target.jpg \
               --model Projective \
               --ratio 0.8
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--img1` | *(required)* | Path to the reference image |
| `--img2` | *(required)* | Path to the target image |
| `--model` | `Projective` | Motion model: `Translation`, `Similarity`, `Affine`, `Projective` |
| `--ratio` | `0.8` | Lowe's distance ratio threshold (lower = stricter filtering) |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Array operations, linear algebra |
| `scipy` | Least-squares solver for DLT |
| `opencv-python` | SIFT extraction, image I/O, warping |
| `matplotlib` | Visualization and plotting |

---

## Applications

This pipeline implements core techniques used across many computer vision systems:

- **Visual SLAM** — Frame-to-frame alignment for real-time localization and mapping
- **Panoramic Stitching** — Seamless composition of overlapping images into wide-field mosaics
- **Planar Object Tracking** — Real-time homography estimation for AR markers and documents
- **Robotics Perception** — Visual odometry for autonomous navigation
- **Remote Sensing** — Multi-temporal registration of satellite and aerial imagery
- **Medical Imaging** — Cross-modality alignment for diagnostic fusion

---

## References

- D. Lowe, *"Distinctive Image Features from Scale-Invariant Keypoints"*, IJCV, 2004
- R. Hartley and A. Zisserman, *"Multiple View Geometry in Computer Vision"*, Cambridge University Press
- M. Fischler and R. Bolles, *"Random Sample Consensus: A Paradigm for Model Fitting"*, Communications of the ACM, 1981

---

## License

This project is provided under the MIT License for educational and research purposes.
