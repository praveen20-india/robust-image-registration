import cv2

def extract_sift_features(image):
    """
    Extracts SIFT keypoints and descriptors from an image.
    
    Args:
        image (numpy.ndarray): Input grayscale image.
        
    Returns:
        tuple: (keypoints, descriptors)
    """
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(image, None)
    return keypoints, descriptors
