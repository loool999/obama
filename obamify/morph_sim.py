"""
obamify/morph_sim.py - Morphing simulation logic
"""

import math
import os
from typing import List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from PIL import Image

from .preset import Preset, UnprocessedPreset
from .types import SeedPos, SeedColor

# Check if we're in web mode
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'

# Import app types
# These would be defined in your app.py
#@dataclass
#class SeedPos:
#    xy: Tuple[float, float]
#
#@dataclass
#class SeedColor:
#    rgba: Tuple[float, float, float, float]


# Constants
PERSONAL_SPACE = 0.95
MAX_VELOCITY = 6.0
ALIGNMENT_FACTOR = 0.7


def factor_curve(x: float) -> float:
    """Calculate force factor curve"""
    return min(x * x * x, 10.0)


# ============================================================================
# Initialization Functions
# ============================================================================

def init_image(
    sidelen: int,
    source: Preset
) -> Tuple[int, List[SeedPos], List[SeedColor], 'Sim']:
    """
    Initialize simulation from a preset image
    
    Args:
        sidelen: Side length of the output image
        source: Preset containing image and assignments
    
    Returns:
        Tuple of (seed_count, seeds, colors, sim)
    """
    # Create image buffer from source data
    img_data = bytes(source.inner.source_img)
    imgpath = Image.frombytes(
        'RGB',
        (source.inner.width, source.inner.height),
        img_data
    )
    
    assignments = source.assignments
    
    # Initialize colors and seeds
    seeds, colors, seeds_n = init_colors(sidelen, imgpath)
    
    # Create simulation
    sim = Sim(name=source.inner.name)
    sim.cells = [CellBody(0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(seeds_n)]
    
    # Set assignments
    sim.set_assignments(assignments, sidelen)
    
    # Set default destination force
    for cell in sim.cells:
        cell.dst_force = 0.14
    
    return seeds_n, seeds, colors, sim


if not IS_WEB:
    def init_canvas(
        sidelen: int,
        source: UnprocessedPreset
    ) -> Tuple[int, List[SeedPos], List[SeedColor], 'Sim']:
        """
        Initialize canvas simulation (desktop only)
        
        Args:
            sidelen: Side length of the output image
            source: Unprocessed preset
        
        Returns:
            Tuple of (seed_count, seeds, colors, sim)
        """
        from .calculate.drawing_process import DRAWING_CANVAS_SIZE
        
        # Create image buffer from source data
        img_data = bytes(source.source_img)
        imgpath = Image.frombytes(
            'RGB',
            (source.width, source.height),
            img_data
        )
        
        # Identity assignments for canvas
        assignments = list(range(DRAWING_CANVAS_SIZE * DRAWING_CANVAS_SIZE))
        
        # Initialize colors and seeds
        seeds, colors, seeds_n = init_colors(sidelen, imgpath)
        
        # Create simulation
        sim = Sim(name=source.name)
        sim.cells = [CellBody(0.0, 0.0, 0.0, 0.0, 0.0) for _ in range(seeds_n)]
        
        # Set assignments
        sim.set_assignments(assignments, sidelen)
        
        return seeds_n, seeds, colors, sim


def init_colors(
    sidelen: int,
    source: Image.Image
) -> Tuple[List[SeedPos], List[SeedColor], int]:
    """
    Initialize seed positions and colors from source image
    
    Args:
        sidelen: Target side length
        source: Source PIL Image
    
    Returns:
        Tuple of (seeds, colors, seed_count)
    """
    # Ensure RGB mode
    if source.mode != 'RGB':
        source = source.convert('RGB')
    
    width = source.width
    height = source.height
    
    assert width == height, "Source image must be square"
    
    seeds_n = width * height
    pixelsize = sidelen / width
    
    seeds = []
    colors = []
    
    # Get pixel data
    pixels = source.load()
    
    for y in range(height):
        for x in range(width):
            p = pixels[x, y]  # PIL uses (x, y) indexing  # type: ignore
            
            # Create seed position
            seeds.append(SeedPos(
                xy=((x + 0.5) * pixelsize, (y + 0.5) * pixelsize)
            ))
            
            # Create seed color (normalize to [0, 1])
            colors.append(SeedColor(
                rgba=(
                    p[0] / 255.0,
                    p[1] / 255.0,
                    p[2] / 255.0,
                    1.0
                )
            ))
    
    return seeds, colors, seeds_n


# ============================================================================
# Cell Body (Particle)
# ============================================================================

@dataclass
class CellBody:
    """
    Individual cell/particle in the simulation
    
    Equivalent to Rust's CellBody struct
    """
    srcx: float
    srcy: float
    dstx: float
    dsty: float
    dst_force: float
    
    velx: float = 0.0
    vely: float = 0.0
    accx: float = 0.0
    accy: float = 0.0
    age: int = 0
    stroke_id: int = 0
    
    if not IS_WEB:
        def set_age(self, age: int):
            """Set cell age (desktop only)"""
            self.age = age
        
        def set_dst_force(self, force: float):
            """Set destination force (desktop only)"""
            self.dst_force = force
        
        def set_stroke_id(self, stroke_id: int):
            """Set stroke ID (desktop only)"""
            self.stroke_id = stroke_id
    
    def update(self, pos: SeedPos):
        """
        Update cell physics
        
        Args:
            pos: Current position (will be modified)
        """
        # Update velocity
        self.velx += self.accx
        self.vely += self.accy
        
        # Reset acceleration
        self.accx = 0.0
        self.accy = 0.0
        
        # Apply friction
        self.velx *= 0.97
        self.vely *= 0.97
        
        # Clamp velocity and update position
        pos.xy = (
            pos.xy[0] + max(-MAX_VELOCITY, min(MAX_VELOCITY, self.velx)),
            pos.xy[1] + max(-MAX_VELOCITY, min(MAX_VELOCITY, self.vely))
        )
        
        # Increment age
        self.age += 1
    
    def apply_dst_force(self, pos: SeedPos, sidelen: float):
        """
        Apply force toward destination
        
        Args:
            pos: Current position
            sidelen: Side length of simulation area
        """
        elapsed = self.age / 60.0
        
        if self.dst_force == 0.0:
            factor = 0.1
        else:
            factor = factor_curve(elapsed * self.dst_force)
        
        # Calculate direction to destination
        dx = self.dstx - pos.xy[0]
        dy = self.dsty - pos.xy[1]
        dist = math.sqrt(dx * dx + dy * dy)
        
        # Apply force
        self.accx += (dx * dist * factor) / sidelen
        self.accy += (dy * dist * factor) / sidelen
    
    def apply_neighbour_force(
        self,
        pos: SeedPos,
        other: SeedPos,
        pixel_size: float
    ) -> float:
        """
        Apply repulsion force from neighbor
        
        Args:
            pos: This cell's position
            other: Other cell's position
            pixel_size: Size of a pixel
        
        Returns:
            Weight value for this interaction
        """
        dx = other.xy[0] - pos.xy[0]
        dy = other.xy[1] - pos.xy[1]
        dist = math.sqrt(dx * dx + dy * dy)
        personal_space = pixel_size * PERSONAL_SPACE
        
        weight = (1.0 / dist) * (personal_space - dist) / personal_space
        
        if dist > 0.0 and dist < personal_space:
            # Push away
            self.accx -= dx * weight
            self.accy -= dy * weight
        elif abs(dist) < 1e-7:  # Equivalent to f32::EPSILON
            # Cells are exactly on top of each other
            # Deterministic pseudo-random push
            x_bits = float_to_bits(pos.xy[0])
            y_bits = float_to_bits(pos.xy[1])
            
            h = x_bits ^ rotate_left(y_bits, 16) ^ 0x9E3779B9
            h ^= h >> 15
            h = (h * 0x85EBCA6B) & 0xFFFFFFFF
            h ^= h >> 13
            hx = h
            
            h2 = hx ^ 0xC2B2AE35
            h2 ^= h2 >> 16
            h2 = (h2 * 0x27D4EB2D) & 0xFFFFFFFF
            h2 ^= h2 >> 15
            
            r1 = hx / 0xFFFFFFFF  # [0, 1)
            r2 = h2 / 0xFFFFFFFF  # [0, 1)
            
            self.accx += (r1 - 0.5) * 0.1
            self.accy += (r2 - 0.5) * 0.1
        
        return max(0.0, weight)
    
    def apply_wall_force(self, pos: SeedPos, sidelen: float, pixel_size: float):
        """
        Apply repulsion from walls
        
        Args:
            pos: Current position
            sidelen: Side length of simulation area
            pixel_size: Size of a pixel
        """
        personal_space = pixel_size * PERSONAL_SPACE * 0.5
        
        # Left/right walls
        if pos.xy[0] < personal_space:
            self.accx += (personal_space - pos.xy[0]) / personal_space
        elif pos.xy[0] > sidelen - personal_space:
            self.accx -= (pos.xy[0] - (sidelen - personal_space)) / personal_space
        
        # Top/bottom walls
        if pos.xy[1] < personal_space:
            self.accy += (personal_space - pos.xy[1]) / personal_space
        elif pos.xy[1] > sidelen - personal_space:
            self.accy -= (pos.xy[1] - (sidelen - personal_space)) / personal_space
    
    def apply_stroke_attraction(
        self,
        pos: SeedPos,
        other_pos: SeedPos,
        weight: float
    ):
        """
        Apply attraction to cells from same stroke
        
        Args:
            pos: This cell's position
            other_pos: Other cell's position
            weight: Strength of attraction
        """
        self.accx += (other_pos.xy[0] - pos.xy[0]) * weight * 0.8
        self.accy += (other_pos.xy[1] - pos.xy[1]) * weight * 0.8


# ============================================================================
# Simulation
# ============================================================================

class Sim:
    """
    Main simulation controller
    
    Equivalent to Rust's Sim struct
    """
    
    def __init__(self, name: str):
        """
        Initialize simulation
        
        Args:
            name: Name of this simulation
        """
        self.cells: List[CellBody] = []
        self.name_str = name
    
    def name(self) -> str:
        """Get simulation name"""
        return self.name_str
    
    def switch(self):
        """Swap source and destination positions"""
        for cell in self.cells:
            # Swap positions
            cell.srcx, cell.dstx = cell.dstx, cell.srcx
            cell.srcy, cell.dsty = cell.dsty, cell.srcy
            cell.age = 0
    
    def update(self, positions: List[SeedPos], sidelen: int):
        """
        Update simulation one step
        
        Args:
            positions: List of current positions (will be modified)
            sidelen: Side length of simulation area
        """
        grid_size = int(math.sqrt(len(self.cells)))
        pixel_size = sidelen / grid_size
        
        # Build spatial grid for efficient neighbor search
        grid: List[List[int]] = [[] for _ in range(len(self.cells))]
        
        for i, p in enumerate(positions):
            x = p.xy[0] / pixel_size
            y = p.xy[1] / pixel_size
            
            grid_x = int(max(0, min(grid_size - 1, math.floor(x))))
            grid_y = int(max(0, min(grid_size - 1, math.floor(y))))
            index = grid_y * grid_size + grid_x
            
            grid[index].append(i)
        
        # Apply wall and destination forces
        for i, cell in enumerate(self.cells):
            cell.apply_wall_force(positions[i], float(sidelen), pixel_size)
            cell.apply_dst_force(positions[i], float(sidelen))
        
        # Apply neighbor forces with spatial grid
        for i in range(len(self.cells)):
            pos = positions[i].xy
            col = int(pos[0] / pixel_size)
            row = int(pos[1] / pixel_size)
            
            avg_xvel = 0.0
            avg_yvel = 0.0
            count = 0.0
            
            # Check 3x3 neighborhood
            for dy in range(3):
                for dx in range(3):
                    ncol = col + dx - 1
                    nrow = row + dy - 1
                    
                    # Bounds check
                    if ncol < 0 or nrow < 0 or ncol >= grid_size or nrow >= grid_size:
                        continue
                    
                    nindex = nrow * grid_size + ncol
                    
                    for other_idx in grid[nindex]:
                        if other_idx == i:
                            continue
                        
                        other_pos = positions[other_idx]
                        weight = self.cells[i].apply_neighbour_force(
                            positions[i],
                            other_pos,
                            pixel_size
                        )
                        
                        # Apply stroke attraction if same stroke
                        if (self.cells[i].stroke_id == self.cells[other_idx].stroke_id):
                            self.cells[i].apply_stroke_attraction(
                                positions[i],
                                other_pos,
                                weight
                            )
                        
                        # Accumulate velocity for alignment
                        avg_xvel += self.cells[other_idx].velx * weight
                        avg_yvel += self.cells[other_idx].vely * weight
                        count += weight
            
            # Apply velocity alignment
            if count > 0.0:
                avg_xvel /= count
                avg_yvel /= count
                
                self.cells[i].accx += (avg_xvel - self.cells[i].velx) * ALIGNMENT_FACTOR
                self.cells[i].accy += (avg_yvel - self.cells[i].vely) * ALIGNMENT_FACTOR
        
        # Update all cells
        for i, cell in enumerate(self.cells):
            cell.update(positions[i])
    
    def set_assignments(self, assignments: List[int], sidelen: int):
        """
        Set pixel assignments (mapping from source to destination)
        
        Args:
            assignments: List where assignments[dst_idx] = src_idx
            sidelen: Side length of simulation area
        """
        width = int(math.sqrt(len(self.cells)))
        pixelsize = sidelen / width
        
        for dst_idx, src_idx in enumerate(assignments):
            src_x = (src_idx % width)
            src_y = (src_idx // width)
            dst_x = (dst_idx % width)
            dst_y = (dst_idx // width)
            
            # Save previous state
            prev = self.cells[src_idx]
            
            # Create new cell
            self.cells[src_idx] = CellBody(
                srcx=(src_x + 0.5) * pixelsize,
                srcy=(src_y + 0.5) * pixelsize,
                dstx=(dst_x + 0.5) * pixelsize,
                dsty=(dst_y + 0.5) * pixelsize,
                dst_force=prev.dst_force
            )
            
            # Restore state
            self.cells[src_idx].age = prev.age
            self.cells[src_idx].stroke_id = prev.stroke_id


# ============================================================================
# Helper Functions
# ============================================================================

def float_to_bits(f: float) -> int:
    """Convert float to bits representation (for deterministic random)"""
    import struct
    return struct.unpack('>I', struct.pack('>f', f))[0]


def rotate_left(value: int, shift: int) -> int:
    """Rotate bits left"""
    shift = shift % 32
    return ((value << shift) | (value >> (32 - shift))) & 0xFFFFFFFF


# ============================================================================
# NumPy-optimized version (optional, for better performance)
# ============================================================================

class SimNumPy:
    """
    NumPy-optimized simulation (faster for large numbers of particles)
    """
    
    def __init__(self, name: str):
        self.name_str = name
        self.n_cells = 0
        
        # Numpy arrays for vectorized operations
        self.srcx: Optional[np.ndarray] = None
        self.srcy: Optional[np.ndarray] = None
        self.dstx: Optional[np.ndarray] = None
        self.dsty: Optional[np.ndarray] = None
        self.velx: Optional[np.ndarray] = None
        self.vely: Optional[np.ndarray] = None
        self.accx: Optional[np.ndarray] = None
        self.accy: Optional[np.ndarray] = None
        self.dst_force: Optional[np.ndarray] = None
        self.age: Optional[np.ndarray] = None
        self.stroke_id: Optional[np.ndarray] = None
    
    def init_cells(self, n: int):
        """Initialize cell arrays"""
        self.n_cells = n
        self.srcx = np.zeros(n, dtype=np.float32)
        self.srcy = np.zeros(n, dtype=np.float32)
        self.dstx = np.zeros(n, dtype=np.float32)
        self.dsty = np.zeros(n, dtype=np.float32)
        self.velx = np.zeros(n, dtype=np.float32)
        self.vely = np.zeros(n, dtype=np.float32)
        self.accx = np.zeros(n, dtype=np.float32)
        self.accy = np.zeros(n, dtype=np.float32)
        self.dst_force = np.full(n, 0.14, dtype=np.float32)
        self.age = np.zeros(n, dtype=np.uint32)
        self.stroke_id = np.zeros(n, dtype=np.uint32)
    
    def update_vectorized(self, positions: np.ndarray, sidelen: int):
        """Vectorized update (much faster for large N)"""
        # positions is shape (N, 2)
        
        # Apply destination forces (vectorized)
        elapsed = self.age / 60.0 # type: ignore
        factors = np.where(
            self.dst_force == 0.0,
            0.1,
            np.minimum(elapsed * self.dst_force, 10.0) ** 3 # type: ignore
        )
        
        dx = self.dstx - positions[:, 0]
        dy = self.dsty - positions[:, 1]
        dist = np.sqrt(dx * dx + dy * dy)
        
        self.accx += (dx * dist * factors) / sidelen  # type: ignore
        self.accy += (dy * dist * factors) / sidelen # type: ignore
        
        # Update velocities and positions
        self.velx = (self.velx + self.accx) * 0.97 # type: ignore
        self.vely = (self.vely + self.accy) * 0.97 # type: ignore
        
        self.accx[:] = 0 # type: ignore
        self.accy[:] = 0 # type: ignore
        
        positions[:, 0] += np.clip(self.velx, -MAX_VELOCITY, MAX_VELOCITY) # type: ignore
        positions[:, 1] += np.clip(self.vely, -MAX_VELOCITY, MAX_VELOCITY) # type: ignore
        
        self.age += 1 # type: ignore


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    from PIL import Image
    
    # Create test image
    test_img = Image.new('RGB', (32, 32))
    pixels = test_img.load()
    for y in range(32):
        for x in range(32):
            pixels[x, y] = (x * 8, y * 8, 128) # type: ignore
    
    # Initialize simulation
    seeds, colors, seeds_n = init_colors(256, test_img)
    print(f"Created {seeds_n} seeds")
    
    # Create simulation
    sim = Sim("test")
    sim.cells = [CellBody(0.0, 0.0, 0.0, 0.0, 0.1) for _ in range(seeds_n)]
    
    # Set identity assignments
    sim.set_assignments(list(range(seeds_n)), 256)
    
    # Run a few simulation steps
    for step in range(10):
        sim.update(seeds, 256)
        print(f"Step {step}: pos[0] = {seeds[0].xy}")
    
    print("Simulation test complete!")