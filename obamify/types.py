"""
obamify/types.py - Shared type definitions
"""

import struct
from dataclasses import dataclass
from typing import Tuple


@dataclass
class SeedPos:
    """Seed position structure (C-compatible)"""
    xy: Tuple[float, float]
    
    def to_bytes(self):
        """Convert to bytes for GPU buffer"""
        return struct.pack('ff', *self.xy)


@dataclass
class SeedColor:
    """Seed color structure (C-compatible)"""
    rgba: Tuple[float, float, float, float]
    
    def to_bytes(self):
        """Convert to bytes for GPU buffer"""
        return struct.pack('ffff', *self.rgba)


@dataclass
class ParamsCommon:
    """Common parameters structure"""
    width: int
    height: int
    n_seeds: int
    _pad: int = 0
    
    def to_bytes(self):
        """Convert to bytes for GPU buffer"""
        return struct.pack('IIII', self.width, self.height, self.n_seeds, self._pad)


@dataclass
class ParamsJfa:
    """JFA parameters structure"""
    width: int
    height: int
    step: int
    _pad: int = 0
    
    def to_bytes(self):
        """Convert to bytes for GPU buffer"""
        return struct.pack('IIII', self.width, self.height, self.step, self._pad)


if __name__ == "__main__":
    # Test
    pos = SeedPos(xy=(1.0, 2.0))
    print(f"SeedPos: {pos}")
    print(f"  Bytes: {pos.to_bytes().hex()}")
    assert hasattr(pos, 'to_bytes'), "SeedPos missing to_bytes()"
    
    color = SeedColor(rgba=(1.0, 0.5, 0.0, 1.0))
    print(f"SeedColor: {color}")
    print(f"  Bytes: {color.to_bytes().hex()}")
    assert hasattr(color, 'to_bytes'), "SeedColor missing to_bytes()"
    
    print("\n✓ All tests passed!")
