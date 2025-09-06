"""
Pose Estimation for HSI Multi-view Images
Uses HLOC (Hierarchical Localization) and SuperGlue for robust matching
"""

import numpy as np
import torch
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import subprocess
import json
import warnings
from dataclasses import dataclass


@dataclass
class PoseEstimationConfig:
    """Configuration for pose estimation"""
    feature_type: str = "superpoint"  # superpoint, sift, orb
    matcher_type: str = "superglue"   # superglue, superpoint+nn, loftr
    max_features: int = 2048
    match_threshold: float = 0.2
    ransac_threshold: float = 5.0
    min_matches: int = 30
    use_hloc: bool = True
    hloc_config: str = "superpoint_aachen"


class HSIPoseEstimator:
    """
    Pose estimation for hyperspectral images using HLOC/SuperGlue
    """
    
    def __init__(self, config: Optional[PoseEstimationConfig] = None):
        """
        Initialize pose estimator
        
        Args:
            config: Pose estimation configuration
        """
        self.config = config or PoseEstimationConfig()
        self.hloc_available = self._check_hloc()
        
        if self.config.use_hloc and not self.hloc_available:
            warnings.warn("HLOC not available, falling back to OpenCV methods")
            self.config.use_hloc = False
            
    def _check_hloc(self) -> bool:
        """Check if HLOC is available"""
        try:
            import hloc
            return True
        except ImportError:
            return False
            
    def estimate_poses(
        self,
        images: Dict[str, np.ndarray],
        intrinsics: Optional[np.ndarray] = None
    ) -> Dict[str, Dict]:
        """
        Estimate camera poses for multiple views
        
        Args:
            images: Dictionary of {view_name: image_array}
            intrinsics: Camera intrinsic matrix (if known)
            
        Returns:
            Dictionary of camera parameters for each view
        """
        if self.config.use_hloc and self.hloc_available:
            return self._estimate_poses_hloc(images, intrinsics)
        else:
            return self._estimate_poses_opencv(images, intrinsics)
            
    def _estimate_poses_hloc(
        self,
        images: Dict[str, np.ndarray],
        intrinsics: Optional[np.ndarray] = None
    ) -> Dict[str, Dict]:
        """Estimate poses using HLOC"""
        from hloc import extract_features, match_features, reconstruction
        from hloc.utils.io import list_h5_names
        
        # Create temporary directory for HLOC processing
        work_dir = Path("./hloc_workspace")
        work_dir.mkdir(exist_ok=True)
        
        # Save images
        image_dir = work_dir / "images"
        image_dir.mkdir(exist_ok=True)
        
        image_paths = {}
        for name, img in images.items():
            # Convert HSI to RGB proxy for feature extraction
            rgb_img = self._hsi_to_rgb_proxy(img)
            img_path = image_dir / f"{name}.png"
            cv2.imwrite(str(img_path), (rgb_img * 255).astype(np.uint8))
            image_paths[name] = img_path
            
        # Extract features
        feature_conf = extract_features.confs[self.config.hloc_config]
        features_path = work_dir / "features.h5"
        
        extract_features.main(
            conf=feature_conf,
            image_dir=image_dir,
            export_dir=work_dir,
            feature_path=features_path
        )
        
        # Match features
        match_conf = match_features.confs["superglue"]
        matches_path = work_dir / "matches.h5"
        
        match_features.main(
            conf=match_conf,
            pairs=self._generate_pairs(list(image_paths.keys())),
            features=features_path,
            matches=matches_path
        )
        
        # Reconstruct
        sfm_dir = work_dir / "sfm"
        sfm_dir.mkdir(exist_ok=True)
        
        reconstruction.main(
            image_dir=image_dir,
            sfm_dir=sfm_dir,
            features=features_path,
            matches=matches_path,
            camera_model="PINHOLE"
        )
        
        # Parse reconstruction results
        poses = self._parse_colmap_model(sfm_dir)
        
        return poses
        
    def _estimate_poses_opencv(
        self,
        images: Dict[str, np.ndarray],
        intrinsics: Optional[np.ndarray] = None
    ) -> Dict[str, Dict]:
        """Estimate poses using OpenCV methods"""
        
        # Convert HSI to RGB proxies
        rgb_images = {}
        for name, img in images.items():
            rgb_images[name] = self._hsi_to_rgb_proxy(img)
            
        # Extract features
        features = {}
        for name, img in rgb_images.items():
            kp, desc = self._extract_features_opencv(img)
            features[name] = (kp, desc)
            
        # Match features between pairs
        matches = {}
        view_names = list(rgb_images.keys())
        for i in range(len(view_names)):
            for j in range(i + 1, len(view_names)):
                name1, name2 = view_names[i], view_names[j]
                matched = self._match_features_opencv(
                    features[name1], features[name2]
                )
                if matched is not None:
                    matches[(name1, name2)] = matched
                    
        # Estimate relative poses
        poses = self._reconstruct_from_matches(
            rgb_images, features, matches, intrinsics
        )
        
        return poses
        
    def _hsi_to_rgb_proxy(self, hsi_image: np.ndarray) -> np.ndarray:
        """
        Convert HSI to RGB proxy for feature extraction
        
        Args:
            hsi_image: HSI data (H, W, C) or (C, H, W)
            
        Returns:
            RGB image (H, W, 3) normalized to [0, 1]
        """
        if hsi_image.ndim != 3:
            raise ValueError(f"Expected 3D array, got shape {hsi_image.shape}")
            
        # Handle different formats
        if hsi_image.shape[0] < hsi_image.shape[2]:  # (C, H, W)
            hsi_image = np.transpose(hsi_image, (1, 2, 0))
            
        h, w, c = hsi_image.shape
        
        # Select bands closest to RGB wavelengths
        # Assuming wavelengths span 400-1000nm uniformly
        wavelengths = np.linspace(400, 1000, c)
        
        # Find closest bands to RGB
        r_idx = np.argmin(np.abs(wavelengths - 630))  # Red ~630nm
        g_idx = np.argmin(np.abs(wavelengths - 530))  # Green ~530nm
        b_idx = np.argmin(np.abs(wavelengths - 460))  # Blue ~460nm
        
        # Extract RGB bands
        rgb = np.stack([
            hsi_image[:, :, r_idx],
            hsi_image[:, :, g_idx],
            hsi_image[:, :, b_idx]
        ], axis=2)
        
        # Normalize to [0, 1]
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
        
        return rgb
        
    def _extract_features_opencv(self, image: np.ndarray) -> Tuple:
        """Extract features using OpenCV"""
        # Convert to uint8
        img_uint8 = (image * 255).astype(np.uint8)
        if img_uint8.ndim == 3:
            img_uint8 = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
            
        if self.config.feature_type == "sift":
            detector = cv2.SIFT_create(nfeatures=self.config.max_features)
        elif self.config.feature_type == "orb":
            detector = cv2.ORB_create(nfeatures=self.config.max_features)
        else:
            # Default to SIFT
            detector = cv2.SIFT_create(nfeatures=self.config.max_features)
            
        keypoints, descriptors = detector.detectAndCompute(img_uint8, None)
        
        return keypoints, descriptors
        
    def _match_features_opencv(
        self,
        features1: Tuple,
        features2: Tuple
    ) -> Optional[List]:
        """Match features between two images"""
        kp1, desc1 = features1
        kp2, desc2 = features2
        
        if desc1 is None or desc2 is None:
            return None
            
        # Create matcher
        if self.config.feature_type == "orb":
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = matcher.match(desc1, desc2)
        else:
            # Use FLANN for SIFT/SURF
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
            search_params = dict(checks=50)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
            
            if desc1.shape[0] < 2 or desc2.shape[0] < 2:
                return None
                
            matches_raw = matcher.knnMatch(desc1, desc2, k=2)
            
            # Lowe's ratio test
            matches = []
            for match_pair in matches_raw:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.7 * n.distance:
                        matches.append(m)
                        
        if len(matches) < self.config.min_matches:
            return None
            
        return matches
        
    def _reconstruct_from_matches(
        self,
        images: Dict[str, np.ndarray],
        features: Dict,
        matches: Dict,
        intrinsics: Optional[np.ndarray] = None
    ) -> Dict[str, Dict]:
        """Reconstruct camera poses from matches"""
        
        # If no intrinsics provided, estimate from image size
        if intrinsics is None:
            # Assume simple pinhole model
            sample_img = next(iter(images.values()))
            h, w = sample_img.shape[:2]
            focal = max(h, w)
            intrinsics = np.array([
                [focal, 0, w/2],
                [0, focal, h/2],
                [0, 0, 1]
            ])
            
        poses = {}
        
        # Use first view as reference
        view_names = list(images.keys())
        ref_name = view_names[0]
        
        # Reference pose (identity)
        poses[ref_name] = {
            'R': np.eye(3),
            't': np.zeros(3),
            'K': intrinsics
        }
        
        # Estimate poses for other views
        for view_name in view_names[1:]:
            # Find matches with reference
            if (ref_name, view_name) in matches:
                match_list = matches[(ref_name, view_name)]
            elif (view_name, ref_name) in matches:
                match_list = matches[(view_name, ref_name)]
                # Reverse matches
                match_list = [cv2.DMatch(m.trainIdx, m.queryIdx, m.distance) 
                             for m in match_list]
            else:
                warnings.warn(f"No matches found between {ref_name} and {view_name}")
                continue
                
            # Get matched points
            kp1, _ = features[ref_name]
            kp2, _ = features[view_name]
            
            pts1 = np.float32([kp1[m.queryIdx].pt for m in match_list])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in match_list])
            
            # Estimate essential matrix
            E, mask = cv2.findEssentialMat(
                pts1, pts2, intrinsics,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=self.config.ransac_threshold
            )
            
            if E is None:
                warnings.warn(f"Failed to estimate essential matrix for {view_name}")
                continue
                
            # Recover pose
            _, R, t, mask = cv2.recoverPose(E, pts1, pts2, intrinsics)
            
            poses[view_name] = {
                'R': R,
                't': t.flatten(),
                'K': intrinsics
            }
            
        return poses
        
    def _generate_pairs(self, view_names: List[str]) -> List[Tuple[str, str]]:
        """Generate view pairs for matching"""
        pairs = []
        for i in range(len(view_names)):
            for j in range(i + 1, len(view_names)):
                pairs.append((view_names[i], view_names[j]))
        return pairs
        
    def _parse_colmap_model(self, model_dir: Path) -> Dict:
        """Parse COLMAP reconstruction output"""
        # This would parse COLMAP's cameras.txt, images.txt, points3D.txt
        # For now, return empty dict
        poses = {}
        
        cameras_file = model_dir / "cameras.txt"
        images_file = model_dir / "images.txt"
        
        if cameras_file.exists() and images_file.exists():
            # Parse camera parameters
            # Implementation would go here
            pass
            
        return poses
        
    def refine_poses(
        self,
        initial_poses: Dict[str, Dict],
        images: Dict[str, np.ndarray],
        bundle_adjust: bool = True
    ) -> Dict[str, Dict]:
        """
        Refine camera poses using bundle adjustment
        
        Args:
            initial_poses: Initial pose estimates
            images: Image dictionary
            bundle_adjust: Whether to perform bundle adjustment
            
        Returns:
            Refined poses
        """
        if not bundle_adjust:
            return initial_poses
            
        # Bundle adjustment would be implemented here
        # Using scipy.optimize or similar
        
        return initial_poses
        
    def save_poses(self, poses: Dict[str, Dict], output_path: str):
        """Save estimated poses to file"""
        save_data = {}
        for name, pose in poses.items():
            save_data[name] = {
                'R': pose['R'].tolist(),
                't': pose['t'].tolist(),
                'K': pose['K'].tolist()
            }
            
        with open(output_path, 'w') as f:
            json.dump(save_data, f, indent=2)
            
    def load_poses(self, input_path: str) -> Dict[str, Dict]:
        """Load poses from file"""
        with open(input_path, 'r') as f:
            data = json.load(f)
            
        poses = {}
        for name, pose_data in data.items():
            poses[name] = {
                'R': np.array(pose_data['R']),
                't': np.array(pose_data['t']),
                'K': np.array(pose_data['K'])
            }
            
        return poses


def estimate_depth_from_stereo(
    img1: np.ndarray,
    img2: np.ndarray,
    pose1: Dict,
    pose2: Dict,
    method: str = "sgbm"
) -> np.ndarray:
    """
    Estimate depth map from stereo pair
    
    Args:
        img1, img2: Image pair
        pose1, pose2: Camera poses
        method: Stereo matching method
        
    Returns:
        Depth map
    """
    # Convert to grayscale if needed
    if img1.ndim == 3:
        gray1 = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray1 = (img1 * 255).astype(np.uint8)
        
    if img2.ndim == 3:
        gray2 = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray2 = (img2 * 255).astype(np.uint8)
        
    # Compute fundamental matrix
    R1, t1 = pose1['R'], pose1['t']
    R2, t2 = pose2['R'], pose2['t']
    K = pose1['K']
    
    # Relative pose
    R_rel = R2 @ R1.T
    t_rel = t2 - R_rel @ t1
    
    # Essential matrix
    t_cross = np.array([
        [0, -t_rel[2], t_rel[1]],
        [t_rel[2], 0, -t_rel[0]],
        [-t_rel[1], t_rel[0], 0]
    ])
    E = t_cross @ R_rel
    
    # Fundamental matrix
    F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
    
    # Rectify images
    h, w = gray1.shape
    _, H1, H2 = cv2.stereoRectifyUncalibrated(
        np.float32([[w/2, h/2]]),  # Dummy points
        np.float32([[w/2, h/2]]),
        F, (w, h)
    )
    
    rect1 = cv2.warpPerspective(gray1, H1, (w, h))
    rect2 = cv2.warpPerspective(gray2, H2, (w, h))
    
    # Compute disparity
    if method == "sgbm":
        stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=128,
            blockSize=11,
            P1=8 * 3 * 11**2,
            P2=32 * 3 * 11**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32
        )
    else:
        stereo = cv2.StereoBM_create(numDisparities=128, blockSize=15)
        
    disparity = stereo.compute(rect1, rect2).astype(np.float32) / 16.0
    
    # Convert disparity to depth
    baseline = np.linalg.norm(t_rel)
    focal = K[0, 0]
    
    depth = (focal * baseline) / (disparity + 1e-8)
    depth[disparity <= 0] = 0
    
    return depth