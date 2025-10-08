"""
obamify/__init__.py - Main package initialization
"""

__version__ = '0.1.0'

# Import shared types FIRST
from .types import SeedPos, SeedColor, ParamsCommon, ParamsJfa

# Import submodules
from . import calculate
from . import preset
from . import morph_sim
from . import gif_recorder
from . import gui

# Import main app
from .app import ObamifyApp

# Conditionally import worker_entry (web only)
import os as _os
if _os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true':
    try:
        from .calculate.worker import worker_entry
        __all__ = [
            'ObamifyApp', 'SeedPos', 'SeedColor', 'ParamsCommon', 'ParamsJfa',
            'calculate', 'preset', 'morph_sim', 'gif_recorder', 'gui',
            'worker_entry'
        ]
    except ImportError:
        __all__ = [
            'ObamifyApp', 'SeedPos', 'SeedColor', 'ParamsCommon', 'ParamsJfa',
            'calculate', 'preset', 'morph_sim', 'gif_recorder', 'gui',
        ]
else:
    # Desktop mode - no worker_entry
    __all__ = [
        'ObamifyApp', 'SeedPos', 'SeedColor', 'ParamsCommon', 'ParamsJfa',
        'calculate', 'preset', 'morph_sim', 'gif_recorder', 'gui',
    ]
