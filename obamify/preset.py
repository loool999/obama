"""
obamify/preset.py - Preset data structures
"""

from dataclasses import dataclass
from typing import List, Dict, Any
import json
import base64


@dataclass
class UnprocessedPreset:
    """
    Unprocessed preset containing source image data
    
    Equivalent to Rust's UnprocessedPreset struct
    """
    name: str
    width: int
    height: int
    source_img: List[int]  # RGB bytes as list of ints
    
    def clone(self):
        """Clone the preset"""
        return UnprocessedPreset(
            name=self.name,
            width=self.width,
            height=self.height,
            source_img=self.source_img.copy()
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary"""
        return {
            'name': self.name,
            'width': self.width,
            'height': self.height,
            'source_img': self.source_img
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'UnprocessedPreset':
        """Deserialize from dictionary"""
        return UnprocessedPreset(
            name=data['name'],
            width=data['width'],
            height=data['height'],
            source_img=data['source_img']
        )
    
    def to_json(self) -> str:
        """Serialize to JSON string"""
        return json.dumps(self.to_dict())
    
    @staticmethod
    def from_json(json_str: str) -> 'UnprocessedPreset':
        """Deserialize from JSON string"""
        return UnprocessedPreset.from_dict(json.loads(json_str))


@dataclass
class Preset:
    """
    Processed preset with assignments
    
    Equivalent to Rust's Preset struct
    """
    inner: UnprocessedPreset
    assignments: List[int]
    
    def clone(self):
        """Clone the preset"""
        return Preset(
            inner=self.inner.clone(),
            assignments=self.assignments.copy()
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary"""
        return {
            'inner': self.inner.to_dict(),
            'assignments': self.assignments
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'Preset':
        """Deserialize from dictionary"""
        return Preset(
            inner=UnprocessedPreset.from_dict(data['inner']),
            assignments=data['assignments']
        )
    
    def to_json(self) -> str:
        """Serialize to JSON string"""
        return json.dumps(self.to_dict())
    
    @staticmethod
    def from_json(json_str: str) -> 'Preset':
        """Deserialize from JSON string"""
        return Preset.from_dict(json.loads(json_str))
    
    @property
    def name(self) -> str:
        """Get the preset name"""
        return self.inner.name
    
    @property
    def width(self) -> int:
        """Get the preset width"""
        return self.inner.width
    
    @property
    def height(self) -> int:
        """Get the preset height"""
        return self.inner.height
    
    @property
    def source_img(self) -> List[int]:
        """Get the source image data"""
        return self.inner.source_img


if __name__ == "__main__":
    # Test preset creation
    print("Testing Preset module...")
    
    # Create unprocessed preset
    unprocessed = UnprocessedPreset(
        name="test",
        width=10,
        height=10,
        source_img=[255, 0, 0] * (10 * 10)  # Red image
    )
    
    print(f"Created unprocessed preset: {unprocessed.name}")
    print(f"  Size: {unprocessed.width}x{unprocessed.height}")
    
    # Create preset
    preset = Preset(
        inner=unprocessed,
        assignments=list(range(10 * 10))
    )
    
    print(f"Created preset: {preset.name}")
    print(f"  Assignments: {len(preset.assignments)}")
    
    # Test serialization
    preset_dict = preset.to_dict()
    print(f"Serialized to dict: {len(str(preset_dict))} chars")
    
    # Test deserialization
    preset2 = Preset.from_dict(preset_dict)
    print(f"Deserialized: {preset2.name}")
    
    # Test clone
    preset3 = preset.clone()
    preset3.inner.name = "modified"
    assert preset.name != preset3.name
    print(f"Clone test passed")
    
    print("\n✓ All preset tests passed!")