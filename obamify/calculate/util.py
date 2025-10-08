"""
obamify/app/calculate/util.py - Utility functions and settings
"""

import os
import base64
import numpy as np
from typing import Protocol, Tuple, List, Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
from uuid import UUID, uuid4
from PIL import Image, ImageOps
import json
from .progress_msg import ProgressMsg


# ============================================================================
# Progress Sink Protocol
# ============================================================================

class ProgressSink(Protocol):
    """
    Protocol for progress message sinks
    
    Equivalent to Rust's ProgressSink trait
    """
    def send(self, msg: 'ProgressMsg'):
        """Send a progress message"""
        ...


class QueueProgressSink:
    """Progress sink using a queue (for threading)"""
    def __init__(self, queue):
        self.queue = queue
    
    def send(self, msg: 'ProgressMsg'):
        try:
            self.queue.put_nowait(msg)
        except:
            pass  # Queue full, ignore


class CallableProgressSink:
    """Progress sink using a callable (for closures/callbacks)"""
    def __init__(self, callback: Callable):
        self.callback = callback
    
    def send(self, msg: 'ProgressMsg'):
        self.callback(msg)


# ============================================================================
# Crop/Scale Settings
# ============================================================================

@dataclass
class CropScale:
    """
    Crop and scale settings for images
    
    Equivalent to Rust's CropScale struct
    """
    x: float = 0.0      # -1: all left, 0: center, 1: all right
    y: float = 0.0      # -1: all top, 0: center, 1: all bottom
    scale: float = 1.0  # 1: fit within frame, >1: zoom in, <1: not allowed
    
    @staticmethod
    def identity() -> 'CropScale':
        """Create identity transform (no crop/scale)"""
        return CropScale(x=0.0, y=0.0, scale=1.0)
    
    def apply(self, img: Image.Image, sidelen: int) -> Image.Image:
        """
        Apply crop and scale to image
        
        Args:
            img: Source image (PIL Image)
            sidelen: Target side length (output will be sidelen x sidelen)
        
        Returns:
            Cropped and scaled image
        """
        w, h = img.size
        
        # Scale must be >= 1.0
        s = max(self.scale, 1.0)
        
        # Calculate crop dimensions
        base_side = min(w, h)
        crop_side = max(1.0, float(int(base_side / s)))
        
        # Ensure crop_side doesn't exceed image dimensions
        crop_side = min(crop_side, float(w), float(h))
        
        # Calculate offsets based on x, y parameters
        max_x_off = max(0.0, w - crop_side)
        max_y_off = max(0.0, h - crop_side)
        
        # Normalize x, y from [-1, 1] to [0, 1]
        xn = (max(-1.0, min(1.0, self.x)) + 1.0) * 0.5
        yn = (max(-1.0, min(1.0, self.y)) + 1.0) * 0.5
        
        # Calculate crop box
        x0 = int(xn * max_x_off)
        y0 = int(yn * max_y_off)
        cs = int(crop_side)
        
        # Crop
        cropped = img.crop((x0, y0, x0 + cs, y0 + cs))
        
        # Resize if needed
        if cs == sidelen:
            return cropped
        else:
            return cropped.resize((sidelen, sidelen), Image.Resampling.LANCZOS)
    
    def to_dict(self) -> Dict[str, float]:
        """Serialize to dictionary"""
        return {
            'x': self.x,
            'y': self.y,
            'scale': self.scale
        }
    
    @staticmethod
    def from_dict(data: Dict[str, float]) -> 'CropScale':
        """Deserialize from dictionary"""
        return CropScale(
            x=data.get('x', 0.0),
            y=data.get('y', 0.0),
            scale=data.get('scale', 1.0)
        )
    
    def clone(self) -> 'CropScale':
        """Clone the crop scale settings"""
        return CropScale(x=self.x, y=self.y, scale=self.scale)


# ============================================================================
# Algorithm Enum
# ============================================================================

class Algorithm(Enum):
    """
    Processing algorithm selection
    
    Equivalent to Rust's Algorithm enum
    """
    OPTIMAL = "Optimal"
    GENETIC = "Genetic"
    
    def to_dict(self) -> str:
        """Serialize to string"""
        return self.value
    
    @staticmethod
    def from_dict(data: str) -> 'Algorithm':
        """Deserialize from string"""
        if data == "Optimal":
            return Algorithm.OPTIMAL
        elif data == "Genetic":
            return Algorithm.GENETIC
        else:
            raise ValueError(f"Unknown algorithm: {data}")


# ============================================================================
# Generation Settings
# ============================================================================

@dataclass
class GenerationSettings:
    """
    Settings for image generation
    
    Equivalent to Rust's GenerationSettings struct
    """
    id: UUID
    name: str
    proximity_importance: int = 13  # Default: 13 (was 20)
    algorithm: Algorithm = Algorithm.GENETIC
    sidelen: int = 128
    custom_target: Optional[Tuple[int, int, List[int]]] = None
    target_crop_scale: CropScale = field(default_factory=CropScale.identity)
    source_crop_scale: CropScale = field(default_factory=CropScale.identity)
    
    @staticmethod
    def default(id: UUID, name: str) -> 'GenerationSettings':
        """Create default settings"""
        return GenerationSettings(
            id=id,
            name=name,
            proximity_importance=13,
            algorithm=Algorithm.GENETIC,
            sidelen=128,
            custom_target=None,
            target_crop_scale=CropScale.identity(),
            source_crop_scale=CropScale.identity()
        )
    
    def get_target(self) -> Tuple[Image.Image, List[int]]:
        """
        Get target image and weights
        
        Returns:
            Tuple of (target_image, weights)
        
        Raises:
            Exception on error
        """
        # Get raw target
        target = self.get_raw_target()
        
        # Apply crop/scale
        target = self.target_crop_scale.apply(target, self.sidelen)
        
        # Get weights
        if self.custom_target is not None:
            # Uniform weights for custom target
            weights = [255] * (self.sidelen * self.sidelen)
        else:
            # Load default weights
            weights_img = self._load_default_weights()
            weights_img = self.target_crop_scale.apply(weights_img, self.sidelen)
            weights = load_weights(weights_img)
        
        return target, weights
    
    def get_raw_target(self) -> Image.Image:
        """Get raw target image (before crop/scale)"""
        if self.custom_target is not None:
            w, h, data = self.custom_target
            # Convert list of ints to bytes
            img_bytes = bytes(data)
            # Create PIL Image from raw RGB data
            img = Image.frombytes('RGB', (w, h), img_bytes)
            return img
        else:
            return self._load_default_target()
    
    def set_raw_target(self, img: Image.Image):
        """Set custom target image"""
        # Ensure RGB mode
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        w, h = img.size
        data = list(img.tobytes())
        self.custom_target = (w, h, data)
    
    def _load_default_target(self) -> Image.Image:
        """Load the default target image (Obama)"""
        target_path = os.path.join(
            os.path.dirname(__file__),
            'target256.png'
        )
        if os.path.exists(target_path):
            return Image.open(target_path).convert('RGB')
        else:
            # Create a placeholder if file doesn't exist
            return Image.new('RGB', (256, 256), (128, 128, 128))
    
    def _load_default_weights(self) -> Image.Image:
        """Load the default weights image"""
        weights_path = os.path.join(
            os.path.dirname(__file__),
            'weights256.png'
        )
        if os.path.exists(weights_path):
            return Image.open(weights_path).convert('RGB')
        else:
            # Create uniform weights if file doesn't exist
            return Image.new('RGB', (256, 256), (255, 255, 255))
    
    def clone(self) -> 'GenerationSettings':
        """Clone the settings"""
        return GenerationSettings(
            id=self.id,
            name=self.name,
            proximity_importance=self.proximity_importance,
            algorithm=self.algorithm,
            sidelen=self.sidelen,
            custom_target=self.custom_target,
            target_crop_scale=self.target_crop_scale.clone(),
            source_crop_scale=self.source_crop_scale.clone()
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary"""
        return {
            'id': str(self.id),
            'name': self.name,
            'proximity_importance': self.proximity_importance,
            'algorithm': self.algorithm.to_dict(),
            'sidelen': self.sidelen,
            'custom_target': self.custom_target,
            'target_crop_scale': self.target_crop_scale.to_dict(),
            'source_crop_scale': self.source_crop_scale.to_dict()
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'GenerationSettings':
        """Deserialize from dictionary"""
        return GenerationSettings(
            id=UUID(data['id']),
            name=data['name'],
            proximity_importance=data.get('proximity_importance', 13),
            algorithm=Algorithm.from_dict(data.get('algorithm', 'Genetic')),
            sidelen=data.get('sidelen', 128),
            custom_target=data.get('custom_target'),
            target_crop_scale=CropScale.from_dict(data.get('target_crop_scale', {})),
            source_crop_scale=CropScale.from_dict(data.get('source_crop_scale', {}))
        )


# ============================================================================
# Helper Functions
# ============================================================================

def get_images(
    source_img: Image.Image,
    settings: GenerationSettings
) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]], List[int]]:
    """
    Get source and target images as pixel tuples
    
    Args:
        source_img: Source image (PIL Image)
        settings: Generation settings
    
    Returns:
        Tuple of (source_pixels, target_pixels, weights)
    
    Raises:
        Exception on error
    """
    # Apply crop/scale to source
    source = settings.source_crop_scale.apply(source_img, settings.sidelen)
    
    # Ensure RGB mode
    if source.mode != 'RGB':
        source = source.convert('RGB')
    
    # Extract source pixels
    source_pixels = [
        (r, g, b)
        for r, g, b in source.getdata()
    ]
    
    # Get target and weights
    target, weights = settings.get_target()
    
    # Ensure RGB mode
    if target.mode != 'RGB':
        target = target.convert('RGB')
    
    # Extract target pixels
    target_pixels = [
        (r, g, b)
        for r, g, b in target.getdata()
    ]
    
    # Verify same length
    assert len(source_pixels) == len(target_pixels), \
        f"Source and target pixel counts don't match: {len(source_pixels)} vs {len(target_pixels)}"
    
    return source_pixels, target_pixels, weights


def load_weights(img: Image.Image) -> List[int]:
    """
    Load weights from an image
    
    Args:
        img: Grayscale or RGB image where brightness indicates weight
    
    Returns:
        List of weight values (one per pixel)
    """
    # Convert to RGB if needed
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    width, height = img.size
    weights = []
    
    # Use red channel as weight
    for r, g, b in img.getdata():
        weights.append(r)
    
    return weights


def save_result(
    target: Image.Image,
    base_name: str,
    source: Image.Image,
    assignments: List[int],
    output_img: Image.Image
) -> str:
    """
    Save processing results to disk
    
    Args:
        target: Target image
        base_name: Base name for directory
        source: Source image
        assignments: Pixel assignments
        output_img: Output image
    
    Returns:
        Directory name where results were saved
    
    Raises:
        Exception on error
    """
    import os
    import json
    
    # Find unique directory name
    dir_name = base_name
    counter = 1
    while os.path.exists(f"./presets/{dir_name}"):
        dir_name = f"{base_name}_{counter}"
        counter += 1
    
    # Create directory
    preset_dir = f"./presets/{dir_name}"
    os.makedirs(preset_dir, exist_ok=True)
    
    # Save images
    output_img.save(f"{preset_dir}/output.png")
    source.save(f"{preset_dir}/source.png")
    target.save(f"{preset_dir}/target.png")
    
    # Save assignments
    with open(f"{preset_dir}/assignments.json", 'w') as f:
        json.dump(assignments, f)
    
    return dir_name


# ============================================================================
# NumPy-based alternative for performance
# ============================================================================

def get_images_numpy(
    source_img: Image.Image,
    settings: GenerationSettings
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get images as numpy arrays (faster for processing)
    
    Args:
        source_img: Source image
        settings: Generation settings
    
    Returns:
        Tuple of (source_array, target_array, weights_array)
        Each array has shape (height, width, 3) for RGB or (height*width,) for weights
    """
    # Apply crop/scale to source
    source = settings.source_crop_scale.apply(source_img, settings.sidelen)
    if source.mode != 'RGB':
        source = source.convert('RGB')
    
    # Convert to numpy array
    source_array = np.array(source, dtype=np.uint8)
    
    # Get target and weights
    target, weights_list = settings.get_target()
    if target.mode != 'RGB':
        target = target.convert('RGB')
    
    target_array = np.array(target, dtype=np.uint8)
    weights_array = np.array(weights_list, dtype=np.int64)
    
    return source_array, target_array, weights_array


def load_weights_numpy(img: Image.Image) -> np.ndarray:
    """Load weights as numpy array"""
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    arr = np.array(img, dtype=np.uint8)
    # Use red channel
    return arr[:, :, 0].flatten().astype(np.int64)


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    from uuid import uuid4
    from PIL import Image
    
    # Create test image
    test_img = Image.new('RGB', (256, 256), (255, 0, 0))
    
    # Create settings
    settings = GenerationSettings.default(uuid4(), "test")
    
    # Test crop/scale
    crop_scale = CropScale(x=0.5, y=0.0, scale=1.5)
    result = crop_scale.apply(test_img, 128)
    print(f"Result size: {result.size}")
    
    # Test get_images
    source_pixels, target_pixels, weights = get_images(test_img, settings)
    print(f"Source pixels: {len(source_pixels)}")
    print(f"Target pixels: {len(target_pixels)}")
    print(f"Weights: {len(weights)}")
    
    # Test serialization
    settings_dict = settings.to_dict()
    settings2 = GenerationSettings.from_dict(settings_dict)
    assert settings2.name == settings.name
    
    print("All tests passed!")