"""
obamify/calculate/__init__.py - Calculate package for image processing
"""

# Constants
SWAPS_PER_GENERATION_PER_PIXEL = 2

# Import main components and re-export them
from .progress_msg import ProgressMsg, ProgressMsgType
from .util import (
    GenerationSettings,
    CropScale,
    Algorithm,
    get_images,
    load_weights,
    ProgressSink,
    QueueProgressSink,
    CallableProgressSink
)
from .process import process
from .heuristic import heuristic

# Conditionally import drawing process (desktop only)
import os as _os
IS_WEB = _os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'

if not IS_WEB:
    try:
        from .drawing_process import (
            PixelData,
            DrawingPixel,
            drawing_process_genetic,
            DRAWING_CANVAS_SIZE,
            STROKE_REWARD
        )
        _has_drawing = True
    except ImportError:
        _has_drawing = False
else:
    _has_drawing = False

# Export all - this makes them available as calculate.ProgressMsg
__all__ = [
    # Constants
    'SWAPS_PER_GENERATION_PER_PIXEL',
    
    # Progress
    'ProgressMsg',
    'ProgressMsgType',
    
    # Settings
    'GenerationSettings',
    'CropScale',
    'Algorithm',
    
    # Utilities
    'get_images',
    'load_weights',
    'ProgressSink',
    'QueueProgressSink',
    'CallableProgressSink',
    
    # Processing
    'process',
    'heuristic',
]

# Add desktop-only exports
if _has_drawing:
    __all__.extend([
        'PixelData',
        'DrawingPixel',
        'drawing_process_genetic',
        'DRAWING_CANVAS_SIZE',
        'STROKE_REWARD',
    ])