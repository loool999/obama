"""
obamify/calculate/heuristic.py - Heuristic calculations
"""

from typing import Tuple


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
    
    Lower values are better. This combines color matching and spatial proximity.
    
    Args:
        src_pos: Source position (x, y)
        dst_pos: Destination position (x, y)
        src_col: Source color (r, g, b) as 0-255
        dst_col: Destination color (r, g, b) as 0-255
        weight: Weight for this pixel (importance)
        proximity_importance: How much to weight spatial distance
    
    Returns:
        Heuristic value (lower is better)
    """
    # Color difference (squared Euclidean distance in RGB space)
    color_diff = (
        (src_col[0] - dst_col[0]) ** 2 +
        (src_col[1] - dst_col[1]) ** 2 +
        (src_col[2] - dst_col[2]) ** 2
    )
    
    # Spatial distance (squared Euclidean distance)
    spatial_diff = (
        (src_pos[0] - dst_pos[0]) ** 2 +
        (src_pos[1] - dst_pos[1]) ** 2
    )
    
    # Combined heuristic
    # Weight controls importance of color match
    # proximity_importance controls importance of keeping pixels near original positions
    return int(color_diff * weight + spatial_diff * proximity_importance)


def heuristic_normalized(
    src_pos: Tuple[int, int],
    dst_pos: Tuple[int, int],
    src_col: Tuple[float, float, float],
    dst_col: Tuple[float, float, float],
    weight: float,
    proximity_importance: float,
    max_dist: float = 1.0
) -> float:
    """
    Normalized heuristic using 0.0-1.0 color values
    
    Args:
        src_pos: Source position (x, y)
        dst_pos: Destination position (x, y)
        src_col: Source color (r, g, b) as 0.0-1.0
        dst_col: Destination color (r, g, b) as 0.0-1.0
        weight: Weight for this pixel
        proximity_importance: Spatial importance factor
        max_dist: Maximum expected distance (for normalization)
    
    Returns:
        Heuristic value (lower is better)
    """
    # Color difference (in normalized space)
    color_diff = (
        (src_col[0] - dst_col[0]) ** 2 +
        (src_col[1] - dst_col[1]) ** 2 +
        (src_col[2] - dst_col[2]) ** 2
    )
    
    # Spatial distance (normalized)
    spatial_diff = (
        (src_pos[0] - dst_pos[0]) ** 2 +
        (src_pos[1] - dst_pos[1]) ** 2
    ) / (max_dist ** 2)
    
    return color_diff * weight + spatial_diff * proximity_importance


# Alternative: LAB color space (perceptually uniform)
def heuristic_lab(
    src_pos: Tuple[int, int],
    dst_pos: Tuple[int, int],
    src_col: Tuple[int, int, int],
    dst_col: Tuple[int, int, int],
    weight: int,
    proximity_importance: int
) -> float:
    """
    Heuristic using LAB color space for perceptually accurate color matching
    
    Requires: pip install colorspacious
    """
    try:
        from colorspacious import cspace_convert
        
        # Convert RGB to LAB
        src_lab = cspace_convert([src_col], "sRGB255", "CIELab")[0]
        dst_lab = cspace_convert([dst_col], "sRGB255", "CIELab")[0]
        
        # Delta E (perceptual color difference)
        color_diff = sum((s - d) ** 2 for s, d in zip(src_lab, dst_lab))
        
    except ImportError:
        # Fallback to RGB if colorspacious not available
        color_diff = (
            (src_col[0] - dst_col[0]) ** 2 +
            (src_col[1] - dst_col[1]) ** 2 +
            (src_col[2] - dst_col[2]) ** 2
        )
    
    # Spatial distance
    spatial_diff = (
        (src_pos[0] - dst_pos[0]) ** 2 +
        (src_pos[1] - dst_pos[1]) ** 2
    )
    
    return color_diff * weight + spatial_diff * proximity_importance


if __name__ == "__main__":
    # Test heuristic
    h1 = heuristic(
        (0, 0),
        (10, 10),
        (255, 0, 0),
        (255, 0, 0),
        weight=1,
        proximity_importance=10
    )
    print(f"Same color, different position: {h1}")
    
    h2 = heuristic(
        (0, 0),
        (0, 0),
        (255, 0, 0),
        (0, 255, 0),
        weight=1,
        proximity_importance=10
    )
    print(f"Different color, same position: {h2}")
    
    h3 = heuristic(
        (0, 0),
        (0, 0),
        (255, 0, 0),
        (255, 0, 0),
        weight=1,
        proximity_importance=10
    )
    print(f"Perfect match: {h3}")