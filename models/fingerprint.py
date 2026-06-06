"""
Bag fingerprinting utilities using OpenCV and PyTorch.
"""
import cv2
import numpy as np
from typing import Tuple, Dict

class BagFingerprintExtractor:
    """Extract visual fingerprint from bag image"""
    
    def __init__(self):
        self.orb = cv2.ORB_create()
        
    def extract_features(self, image_path: str) -> Dict:
        """
        Extract visual features from bag image.
        
        Returns:
        - color_histogram
        - texture_features (SIFT/ORB keypoints)
        - shape_descriptors
        - edge_features
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Extract color histogram
        hist_b = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist_g = cv2.calcHist([img], [1], None, [256], [0, 256])
        hist_r = cv2.calcHist([img], [2], None, [256], [0, 256])
        
        # Detect keypoints and descriptors
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        
        return {
            "color_histogram": {
                "b": hist_b.flatten().tolist(),
                "g": hist_g.flatten().tolist(),
                "r": hist_r.flatten().tolist(),
            },
            "keypoints": len(kp) if kp else 0,
            "descriptors": des.tolist() if des is not None else None,
        }
    
    def generate_fingerprint_vector(self, features: Dict) -> str:
        """
        Convert extracted features into a fingerprint vector.
        For MVP: return base64-encoded feature data
        """
        import json
        import base64
        
        vector_str = json.dumps(features)
        fingerprint = base64.b64encode(vector_str.encode()).decode()
        return fingerprint

class BagMatcher:
    """Compare two bag fingerprints"""
    
    def compare_fingerprints(self, fp1: str, fp2: str) -> Tuple[float, str]:
        """
        Compare two fingerprints using cosine similarity.
        
        Returns:
        - confidence_score (0-1)
        - reason
        """
        import json
        import base64
        from sklearn.metrics.pairwise import cosine_similarity
        
        try:
            # Decode fingerprints
            f1_str = base64.b64decode(fp1).decode()
            f2_str = base64.b64decode(fp2).decode()
            
            f1 = json.loads(f1_str)
            f2 = json.loads(f2_str)
            
            # Compare color histograms
            if "color_histogram" in f1 and "color_histogram" in f2:
                hist1 = np.array(f1["color_histogram"]["r"] + 
                               f1["color_histogram"]["g"] + 
                               f1["color_histogram"]["b"])
                hist2 = np.array(f2["color_histogram"]["r"] + 
                               f2["color_histogram"]["g"] + 
                               f2["color_histogram"]["b"])
                
                similarity = cosine_similarity([hist1], [hist2])[0][0]
                return (similarity, f"Color histogram similarity: {similarity:.2%}")
            
            return (0.5, "Unable to compare fingerprints")
        except Exception as e:
            return (0.0, f"Error comparing fingerprints: {str(e)}")
