"""
obamify/calculate/process.py - Main processing functions
"""

import os
from typing import Callable
from PIL import Image

from ..preset import UnprocessedPreset
from .util import GenerationSettings, get_images
from .progress_msg import ProgressMsg
from .heuristic import heuristic

# Check if we're in web mode
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'


def process(
    source: UnprocessedPreset,
    settings: GenerationSettings,
    progress_sink: Callable[[ProgressMsg], None]
) -> None:
    """
    Main processing function
    
    This is the entry point called by workers to process an image.
    
    Args:
        source: Source preset to process
        settings: Generation settings
        progress_sink: Callback for progress updates
    
    Raises:
        Exception on processing error
    """
    try:
        # Send started message
        progress_sink(ProgressMsg.started("Beginning image processing"))
        
        # Load source image
        img_data = bytes(source.source_img)
        source_img = Image.frombytes('RGB', (source.width, source.height), img_data)
        
        # Get processed images
        progress_sink(ProgressMsg.status("Loading and processing images"))
        source_pixels, target_pixels, weights = get_images(source_img, settings)
        
        # Choose algorithm
        from .util import Algorithm
        
        if settings.algorithm == Algorithm.OPTIMAL:
            progress_sink(ProgressMsg.status("Using optimal algorithm"))
            result = process_optimal(source_pixels, target_pixels, weights, settings, progress_sink)
        elif settings.algorithm == Algorithm.GENETIC:
            progress_sink(ProgressMsg.status("Using genetic algorithm"))
            result = process_genetic(source_pixels, target_pixels, weights, settings, progress_sink)
        else:
            raise ValueError(f"Unknown algorithm: {settings.algorithm}")
        
        # Send completion
        progress_sink(ProgressMsg.complete(
            result=result,
            message="Processing complete"
        ))
        
    except Exception as e:
        # Send error
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        progress_sink(ProgressMsg.error(error_msg))
        raise


def process_optimal(
    source_pixels,
    target_pixels,
    weights,
    settings: GenerationSettings,
    progress_sink: Callable[[ProgressMsg], None]
) -> dict:
    """
    Optimal assignment algorithm (Hungarian algorithm)
    
    Very slow for large images, but gives optimal result.
    
    Args:
        source_pixels: List of source pixel colors
        target_pixels: List of target pixel colors
        weights: Pixel weights
        settings: Generation settings
        progress_sink: Progress callback
    
    Returns:
        Dictionary with 'assignments' key
    """
    try:
        from scipy.optimize import linear_sum_assignment
        import numpy as np
    except ImportError:
        raise ImportError("Optimal algorithm requires scipy. Install with: pip install scipy")
    
    n = len(source_pixels)
    sidelen = settings.sidelen
    
    progress_sink(ProgressMsg.status(f"Building cost matrix ({n}x{n})"))
    
    # Build cost matrix
    cost_matrix = np.zeros((n, n), dtype=np.float64)
    
    for src_idx in range(n):
        if src_idx % 100 == 0:
            progress_sink(ProgressMsg.progress(src_idx, n, "Building cost matrix"))
        
        src_x = src_idx % sidelen
        src_y = src_idx // sidelen
        src_col = source_pixels[src_idx]
        
        for dst_idx in range(n):
            dst_x = dst_idx % sidelen
            dst_y = dst_idx // sidelen
            dst_col = target_pixels[dst_idx]
            
            cost_matrix[src_idx, dst_idx] = heuristic(
                (src_x, src_y),
                (dst_x, dst_y),
                src_col,
                dst_col,
                weights[dst_idx],
                settings.proximity_importance
            )
    
    progress_sink(ProgressMsg.status("Solving optimal assignment"))
    
    # Solve
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # col_ind[i] is the destination index for source pixel i
    assignments = col_ind.tolist()
    
    progress_sink(ProgressMsg.status(f"Optimal solution found, cost: {cost_matrix[row_ind, col_ind].sum()}"))
    
    return {'assignments': assignments}


def process_genetic(
    source_pixels,
    target_pixels,
    weights,
    settings: GenerationSettings,
    progress_sink: Callable[[ProgressMsg], None]
) -> dict:
    """
    Genetic algorithm for pixel assignment
    
    Faster than optimal but gives approximate result.
    
    Args:
        source_pixels: List of source pixel colors
        target_pixels: List of target pixel colors
        weights: Pixel weights
        settings: Generation settings
        progress_sink: Progress callback
    
    Returns:
        Dictionary with 'assignments' key
    """
    import random
    from . import SWAPS_PER_GENERATION_PER_PIXEL
    
    n = len(source_pixels)
    sidelen = settings.sidelen
    
    # Start with identity assignment
    assignments = list(range(n))
    
    # Calculate initial heuristics
    heuristics = []
    for i in range(n):
        src_x = i % sidelen
        src_y = i // sidelen
        dst_x = assignments[i] % sidelen
        dst_y = assignments[i] // sidelen
        
        h = heuristic(
            (src_x, src_y),
            (dst_x, dst_y),
            source_pixels[i],
            target_pixels[assignments[i]],
            weights[assignments[i]],
            settings.proximity_importance
        )
        heuristics.append(h)
    
    total_cost = sum(heuristics)
    progress_sink(ProgressMsg.status(f"Initial cost: {total_cost}"))
    
    # Random number generator
    rng = random.Random(42)
    
    # Genetic algorithm parameters
    max_generations = 1000
    swaps_per_generation = SWAPS_PER_GENERATION_PER_PIXEL * n
    
    best_cost = total_cost
    generations_without_improvement = 0
    
    for generation in range(max_generations):
        swaps_made = 0
        
        for _ in range(swaps_per_generation):
            # Pick two random positions
            i = rng.randint(0, n - 1)
            j = rng.randint(0, n - 1)
            
            if i == j:
                continue
            
            # Calculate cost of swap
            i_x = i % sidelen
            i_y = i // sidelen
            j_x = j % sidelen
            j_y = j // sidelen
            
            # Current assignments
            i_dst = assignments[i]
            j_dst = assignments[j]
            
            i_dst_x = i_dst % sidelen
            i_dst_y = i_dst // sidelen
            j_dst_x = j_dst % sidelen
            j_dst_y = j_dst // sidelen
            
            # Calculate cost if we swap
            new_i_h = heuristic(
                (i_x, i_y),
                (j_dst_x, j_dst_y),
                source_pixels[i],
                target_pixels[j_dst],
                weights[j_dst],
                settings.proximity_importance
            )
            
            new_j_h = heuristic(
                (j_x, j_y),
                (i_dst_x, i_dst_y),
                source_pixels[j],
                target_pixels[i_dst],
                weights[i_dst],
                settings.proximity_importance
            )
            
            improvement = (heuristics[i] - new_i_h) + (heuristics[j] - new_j_h)
            
            if improvement > 0:
                # Swap is beneficial
                assignments[i], assignments[j] = assignments[j], assignments[i]
                heuristics[i] = new_i_h
                heuristics[j] = new_j_h
                total_cost -= improvement
                swaps_made += 1
        
        # Progress update
        if generation % 10 == 0:
            progress_sink(ProgressMsg.progress(
                generation,
                max_generations,
                f"Generation {generation}, cost: {total_cost}, swaps: {swaps_made}"
            ))
        
        # Check for improvement
        if total_cost < best_cost:
            best_cost = total_cost
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1
        
        # Early stopping if no improvement
        if generations_without_improvement > 50:
            progress_sink(ProgressMsg.status(
                f"Converged after {generation} generations"
            ))
            break
        
        # Stop if very few swaps
        if swaps_made < 10:
            progress_sink(ProgressMsg.status(
                f"Converged (few swaps) after {generation} generations"
            ))
            break
    
    progress_sink(ProgressMsg.status(f"Final cost: {total_cost}"))
    
    return {'assignments': assignments}


if __name__ == "__main__":
    print("Process module loaded")
    
    # Test with small image
    from ..preset import UnprocessedPreset
    from .util import GenerationSettings
    from uuid import uuid4
    
    # Create test data
    test_source = UnprocessedPreset(
        name="test",
        width=16,
        height=16,
        source_img=[255, 0, 0] * (16 * 16)  # Red image
    )
    
    test_settings = GenerationSettings.default(uuid4(), "test")
    test_settings.sidelen = 16
    
    # Progress callback
    def print_progress(msg: ProgressMsg):
        print(f"Progress: {msg}")
    
    # Test genetic algorithm
    try:
        process(test_source, test_settings, print_progress)
        print("Test passed!")
    except Exception as e:
        print(f"Test failed: {e}")