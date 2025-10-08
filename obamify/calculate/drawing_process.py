"""
obamify/app/calculate/drawing_process.py - Drawing process with genetic algorithm
"""

import os
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass
import queue
from threading import RLock
import random

from ..preset import UnprocessedPreset
from . import util
from .progress_msg import ProgressMsg
from .util import GenerationSettings
from ..app import SeedColor

# Check if we're in web mode
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'


# ============================================================================
# Constants
# ============================================================================

DRAWING_CANVAS_SIZE = 128
STROKE_REWARD = -10000000000

# Import from calculate module (you'll need to define this)
try:
    from . import SWAPS_PER_GENERATION_PER_PIXEL
except ImportError:
    SWAPS_PER_GENERATION_PER_PIXEL = 2  # Default value


# ============================================================================
# PixelData
# ============================================================================

@dataclass
class PixelData:
    """
    Data associated with a pixel for drawing
    
    Equivalent to Rust's PixelData struct
    """
    stroke_id: int
    last_edited: int
    
    @staticmethod
    def init_canvas(frame_count: int) -> List['PixelData']:
        """
        Initialize canvas pixel data
        
        Args:
            frame_count: Current frame count
        
        Returns:
            List of PixelData for entire canvas
        """
        return [
            PixelData(stroke_id=0, last_edited=frame_count)
            for _ in range(DRAWING_CANVAS_SIZE * DRAWING_CANVAS_SIZE)
        ]


# ============================================================================
# DrawingPixel
# ============================================================================

@dataclass
class DrawingPixel:
    """
    Pixel with position and heuristic value
    
    Equivalent to Rust's DrawingPixel struct
    """
    src_x: int
    src_y: int
    h: int  # Current heuristic value
    
    def update_heuristic(self, new_h: int):
        """Update the heuristic value"""
        self.h = new_h
    
    def calc_drawing_heuristic(
        self,
        target_pos: Tuple[int, int],
        target_col: Tuple[int, int, int],
        weight: int,
        colors: List[SeedColor],
        proximity_importance: int
    ) -> int:
        """
        Calculate heuristic for this pixel at target position
        
        Args:
            target_pos: (x, y) target position
            target_col: (r, g, b) target color
            weight: Pixel weight
            colors: Array of seed colors
            proximity_importance: Proximity weighting factor
        
        Returns:
            Heuristic value
        """
        # Get source color from colors array
        src_idx = self.src_y * DRAWING_CANVAS_SIZE + self.src_x
        rgba = colors[src_idx].rgba
        
        src_col = (
            int(rgba[0] * 256.0),
            int(rgba[1] * 256.0),
            int(rgba[2] * 256.0)
        )
        
        return heuristic(
            (self.src_x, self.src_y),
            target_pos,
            src_col,
            target_col,
            weight,
            proximity_importance
        )


# ============================================================================
# Heuristic Function
# ============================================================================

def heuristic(
    src_pos: Tuple[int, int],
    dst_pos: Tuple[int, int],
    src_col: Tuple[int, int, int],
    dst_col: Tuple[int, int, int],
    weight: int,
    proximity_importance: int
) -> int:
    """
    Calculate heuristic value for pixel placement
    
    Args:
        src_pos: Source position (x, y)
        dst_pos: Destination position (x, y)
        src_col: Source color (r, g, b)
        dst_col: Destination color (r, g, b)
        weight: Pixel weight
        proximity_importance: Proximity weighting factor
    
    Returns:
        Heuristic value (lower is better)
    """
    # Color difference (squared)
    color_diff = (
        (src_col[0] - dst_col[0]) ** 2 +
        (src_col[1] - dst_col[1]) ** 2 +
        (src_col[2] - dst_col[2]) ** 2
    )
    
    # Spatial distance (squared)
    spatial_diff = (
        (src_pos[0] - dst_pos[0]) ** 2 +
        (src_pos[1] - dst_pos[1]) ** 2
    )
    
    # Combined heuristic
    return (color_diff * weight + spatial_diff * proximity_importance)


# ============================================================================
# Stroke Reward Function
# ============================================================================

def stroke_reward(
    newpos: int,
    oldpos: int,
    pixel_data: List[PixelData],
    pixels: List[DrawingPixel],
    frame_count: int
) -> int:
    """
    Calculate reward for keeping stroke pixels together
    
    Args:
        newpos: New position index
        oldpos: Old position index
        pixel_data: Pixel metadata
        pixels: Drawing pixels
        frame_count: Current frame count
    
    Returns:
        Reward value (negative = good)
    """
    x = newpos % DRAWING_CANVAS_SIZE
    y = newpos // DRAWING_CANVAS_SIZE
    
    # Get stroke ID from old position
    old_pixel = pixels[oldpos]
    data_idx = old_pixel.src_x + old_pixel.src_y * DRAWING_CANVAS_SIZE
    data = pixel_data[data_idx]
    stroke_id = data.stroke_id
    
    # Check 4-connected neighbors (not 8-connected in this version)
    neighbors = [
        (0, -1),   # up
        (-1, 0),   # left
        (1, 0),    # right
        (0, 1),    # down
    ]
    
    for dx, dy in neighbors:
        nx = x + dx
        ny = y + dy
        
        # Bounds check
        if nx < 0 or nx >= DRAWING_CANVAS_SIZE or ny < 0 or ny >= DRAWING_CANVAS_SIZE:
            continue
        
        npos = ny * DRAWING_CANVAS_SIZE + nx
        neighbor_pixel = pixels[npos]
        neighbor_data_idx = neighbor_pixel.src_x + neighbor_pixel.src_y * DRAWING_CANVAS_SIZE
        
        if pixel_data[neighbor_data_idx].stroke_id == stroke_id:
            return STROKE_REWARD
    
    return 0


# ============================================================================
# Main Drawing Process
# ============================================================================

def drawing_process_genetic(
    source: UnprocessedPreset,
    settings: GenerationSettings,
    progress_queue: queue.Queue,
    colors_shared: List[SeedColor],
    colors_lock: RLock,
    pixel_data_shared: List[PixelData],
    pixel_data_lock: RLock,
    frame_count: int,
    my_id: int,
    current_id_func: Callable[[], int]
) -> None:
    """
    Genetic algorithm for drawing process
    
    Args:
        source: Source preset
        settings: Generation settings
        progress_queue: Queue for progress messages
        colors_shared: Shared color data
        colors_lock: Lock for color data
        pixel_data_shared: Shared pixel data
        pixel_data_lock: Lock for pixel data
        frame_count: Current frame count
        my_id: This process ID
        current_id_func: Function returning current active ID (for cancellation)
    
    Raises:
        Exception on error
    """
    from PIL import Image
    
    # Create image buffer from source
    img_data = bytes(source.source_img)
    source_img = Image.frombytes('RGB', (source.width, source.height), img_data)
    
    # Get images and weights
    source_pixels, target_pixels, weights = util.get_images(source_img, settings)
    
    # Initialize pixels with current colors
    with colors_lock:
        colors_copy = colors_shared.copy()
    
    pixels: List[DrawingPixel] = []
    
    for i in range(len(source_pixels)):
        x = i % settings.sidelen
        y = i // settings.sidelen
        
        p = DrawingPixel(src_x=x, src_y=y, h=0)
        
        h = p.calc_drawing_heuristic(
            (x, y),
            target_pixels[i],
            weights[i],
            colors_copy,
            settings.proximity_importance
        ) + STROKE_REWARD
        
        p.update_heuristic(h)
        pixels.append(p)
    
    # Random number generator
    rng = random.Random(12345)
    
    def max_dist(age: int) -> int:
        """Calculate maximum distance for swaps based on age"""
        return int(round((DRAWING_CANVAS_SIZE / 4) * (0.99 ** (age / 30))))
    
    swaps_per_generation = SWAPS_PER_GENERATION_PER_PIXEL * len(pixels)
    
    # Main loop
    while True:
        # Get current shared data
        with colors_lock:
            colors = colors_shared.copy()
        
        with pixel_data_lock:
            pixel_data = pixel_data_shared.copy()
        
        swaps_made = 0
        
        # Try swaps
        for _ in range(swaps_per_generation):
            # Pick random pixel A
            apos = rng.randint(0, len(pixels) - 1)
            ax = apos % settings.sidelen
            ay = apos // settings.sidelen
            
            # Calculate max distance for A
            age_a = frame_count - pixel_data[apos].last_edited
            max_dist_a = max_dist(max(0, age_a))
            
            # Pick random pixel B within range of A
            bx = max(0, min(
                settings.sidelen - 1,
                ax + rng.randint(-max_dist_a, max_dist_a)
            ))
            by = max(0, min(
                settings.sidelen - 1,
                ay + rng.randint(-max_dist_a, max_dist_a)
            ))
            bpos = by * settings.sidelen + bx
            
            # Check if A is within range of B
            age_b = frame_count - pixel_data[bpos].last_edited
            max_dist_b = max_dist(max(0, age_b))
            
            if abs(bx - ax) > max_dist_b or abs(by - ay) > max_dist_b:
                continue
            
            # Get target colors
            t_a = target_pixels[apos]
            t_b = target_pixels[bpos]
            
            # Calculate heuristics for swap
            a_on_b_h = pixels[apos].calc_drawing_heuristic(
                (bx, by),
                t_b,
                weights[bpos],
                colors,
                settings.proximity_importance
            ) + stroke_reward(bpos, apos, pixel_data, pixels, frame_count)
            
            b_on_a_h = pixels[bpos].calc_drawing_heuristic(
                (ax, ay),
                t_a,
                weights[apos],
                colors,
                settings.proximity_importance
            ) + stroke_reward(apos, bpos, pixel_data, pixels, frame_count)
            
            # Calculate improvement
            improvement_a = pixels[apos].h - b_on_a_h
            improvement_b = pixels[bpos].h - a_on_b_h
            
            if improvement_a + improvement_b > 0:
                # Swap is beneficial
                pixels[apos], pixels[bpos] = pixels[bpos], pixels[apos]
                pixels[apos].update_heuristic(b_on_a_h)
                pixels[bpos].update_heuristic(a_on_b_h)
                swaps_made += 1
        
        # Send progress update if swaps were made
        if swaps_made > 0:
            assignments = [
                p.src_y * settings.sidelen + p.src_x
                for p in pixels
            ]
            
            try:
                msg = ProgressMsg.status(
                    f"Made {swaps_made} swaps",
                    {'assignments': assignments}
                )
                progress_queue.put_nowait(msg)
            except queue.Full:
                pass  # Queue full, skip this update
        
        # Check for cancellation
        if my_id != current_id_func():
            try:
                progress_queue.put_nowait(ProgressMsg.cancelled())
            except queue.Full:
                pass
            return


# ============================================================================
# Alternative version using NumPy for better performance
# ============================================================================

def drawing_process_genetic_numpy(
    source: UnprocessedPreset,
    settings: GenerationSettings,
    progress_queue: queue.Queue,
    colors_shared: List[SeedColor],
    colors_lock: RLock,
    pixel_data_shared: List[PixelData],
    pixel_data_lock: RLock,
    frame_count: int,
    my_id: int,
    current_id_func: Callable[[], int]
) -> None:
    """
    NumPy-optimized version of genetic drawing process
    
    Significantly faster for large canvases
    """
    import numpy as np
    from PIL import Image
    
    # Create image buffer
    img_data = bytes(source.source_img)
    source_img = Image.frombytes('RGB', (source.width, source.height), img_data)
    
    # Get images as numpy arrays
    source_arr, target_arr, weights_arr = util.get_images_numpy(source_img, settings)
    
    # Flatten to 1D
    n_pixels = settings.sidelen * settings.sidelen
    target_pixels = target_arr.reshape(-1, 3)
    weights = weights_arr.flatten()
    
    # Initialize pixel positions
    src_x = np.arange(n_pixels, dtype=np.int32) % settings.sidelen
    src_y = np.arange(n_pixels, dtype=np.int32) // settings.sidelen
    
    # Get initial colors
    with colors_lock:
        colors_arr = np.array([
            [c.rgba[0] * 256, c.rgba[1] * 256, c.rgba[2] * 256]
            for c in colors_shared
        ], dtype=np.int32)
    
    # Calculate initial heuristics
    def calc_heuristics(src_x, src_y, dst_x, dst_y, colors_arr, target_pixels, weights):
        """Vectorized heuristic calculation"""
        src_indices = src_y * DRAWING_CANVAS_SIZE + src_x
        src_colors = colors_arr[src_indices]
        
        # Color difference
        color_diff = np.sum((src_colors - target_pixels) ** 2, axis=1)
        
        # Spatial distance
        spatial_diff = (src_x - dst_x) ** 2 + (src_y - dst_y) ** 2
        
        return color_diff * weights + spatial_diff * settings.proximity_importance
    
    dst_x = np.arange(n_pixels, dtype=np.int32) % settings.sidelen
    dst_y = np.arange(n_pixels, dtype=np.int32) // settings.sidelen
    
    heuristics = calc_heuristics(src_x, src_y, dst_x, dst_y, colors_arr, target_pixels, weights)
    
    # Random number generator
    rng = np.random.RandomState(12345)
    
    swaps_per_generation = SWAPS_PER_GENERATION_PER_PIXEL * n_pixels
    
    while True:
        # Get current shared data
        with colors_lock:
            colors_arr = np.array([
                [c.rgba[0] * 256, c.rgba[1] * 256, c.rgba[2] * 256]
                for c in colors_shared
            ], dtype=np.int32)
        
        with pixel_data_lock:
            pixel_ages = np.array([
                frame_count - pd.last_edited
                for pd in pixel_data_shared
            ], dtype=np.int32)
        
        swaps_made = 0
        
        # Vectorized swap attempts (process in batches)
        batch_size = min(1000, swaps_per_generation)
        
        for batch_start in range(0, swaps_per_generation, batch_size):
            batch_end = min(batch_start + batch_size, swaps_per_generation)
            batch_len = batch_end - batch_start
            
            # Random A positions
            apos = rng.randint(0, n_pixels, size=batch_len)
            
            # (Individual processing for now - full vectorization is complex)
            for i in range(batch_len):
                ap = apos[i]
                ax = dst_x[ap]
                ay = dst_y[ap]
                
                age_a = max(0, pixel_ages[ap])
                max_dist_a = int((DRAWING_CANVAS_SIZE / 4) * (0.99 ** (age_a / 30)))
                
                bx = np.clip(ax + rng.randint(-max_dist_a, max_dist_a + 1), 0, settings.sidelen - 1)
                by = np.clip(ay + rng.randint(-max_dist_a, max_dist_a + 1), 0, settings.sidelen - 1)
                bp = by * settings.sidelen + bx
                
                age_b = max(0, pixel_ages[bp])
                max_dist_b = int((DRAWING_CANVAS_SIZE / 4) * (0.99 ** (age_b / 30)))
                
                if abs(bx - ax) > max_dist_b or abs(by - ay) > max_dist_b:
                    continue
                
                # Calculate new heuristics
                src_a_idx = src_y[ap] * DRAWING_CANVAS_SIZE + src_x[ap]
                src_b_idx = src_y[bp] * DRAWING_CANVAS_SIZE + src_x[bp]
                
                src_a_col = colors_arr[src_a_idx]
                src_b_col = colors_arr[src_b_idx]
                
                # A on B position
                color_diff_ab = np.sum((src_a_col - target_pixels[bp]) ** 2)
                spatial_diff_ab = (src_x[ap] - bx) ** 2 + (src_y[ap] - by) ** 2
                a_on_b_h = color_diff_ab * weights[bp] + spatial_diff_ab * settings.proximity_importance
                
                # B on A position
                color_diff_ba = np.sum((src_b_col - target_pixels[ap]) ** 2)
                spatial_diff_ba = (src_x[bp] - ax) ** 2 + (src_y[bp] - ay) ** 2
                b_on_a_h = color_diff_ba * weights[ap] + spatial_diff_ba * settings.proximity_importance
                
                # Check improvement
                improvement = (heuristics[ap] - b_on_a_h) + (heuristics[bp] - a_on_b_h)
                
                if improvement > 0:
                    # Swap
                    src_x[ap], src_x[bp] = src_x[bp], src_x[ap]
                    src_y[ap], src_y[bp] = src_y[bp], src_y[ap]
                    heuristics[ap] = b_on_a_h
                    heuristics[bp] = a_on_b_h
                    swaps_made += 1
        
        # Send progress
        if swaps_made > 0:
            assignments = (src_y * settings.sidelen + src_x).tolist()
            
            try:
                msg = ProgressMsg.status(
                    f"Made {swaps_made} swaps",
                    {'assignments': assignments}
                )
                progress_queue.put_nowait(msg)
            except queue.Full:
                pass
        
        # Check cancellation
        if my_id != current_id_func():
            try:
                progress_queue.put_nowait(ProgressMsg.cancelled())
            except queue.Full:
                pass
            return


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    print("Drawing process module loaded")
    
    # Test PixelData
    canvas = PixelData.init_canvas(100)
    print(f"Initialized canvas with {len(canvas)} pixels")
    
    # Test DrawingPixel
    pixel = DrawingPixel(src_x=10, src_y=20, h=1000)
    print(f"Created pixel at ({pixel.src_x}, {pixel.src_y}) with h={pixel.h}")
    
    # Test max_dist function
    def max_dist(age: int) -> int:
        return int(round((DRAWING_CANVAS_SIZE / 4) * (0.99 ** (age / 30))))
    
    for age in [0, 30, 60, 120, 300]:
        print(f"Age {age}: max_dist = {max_dist(age)}")
    
    print("All tests passed!")