"""
obamify/gif_recorder.py - GIF recording with GPU texture readback
"""

import os
import io
from typing import Optional, List, Tuple
from dataclasses import dataclass
from enum import Enum
from threading import Lock
import asyncio

from PIL import Image

# Check if we're in web mode
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'

# Constants
GIF_FRAMERATE = 8
GIF_RESOLUTION = 460
GIF_NUM_FRAMES = 140
GIF_SPEED = 1.5
GIF_PALETTE_SAMPLEFAC = 1


# ============================================================================
# GIF Status
# ============================================================================

class GifStatus:
    """
    GIF recording status
    
    Equivalent to Rust's GifStatus enum
    """
    
    class Type(Enum):
        NONE = "none"
        RECORDING = "recording"
        COMPLETE = "complete"
        ERROR = "error"
    
    def __init__(self, status_type: Type, data=None):
        self.type = status_type
        self.data = data
    
    @staticmethod
    def none():
        """Create None status"""
        return GifStatus(GifStatus.Type.NONE)
    
    @staticmethod
    def recording():
        """Create Recording status"""
        return GifStatus(GifStatus.Type.RECORDING)
    
    @staticmethod
    def complete(filepath: Optional[str] = None):
        """Create Complete status"""
        return GifStatus(GifStatus.Type.COMPLETE, filepath)
    
    @staticmethod
    def error(message: str):
        """Create Error status"""
        return GifStatus(GifStatus.Type.ERROR, message)
    
    def is_recording(self) -> bool:
        """Check if recording"""
        return self.type == GifStatus.Type.RECORDING
    
    def not_recording(self) -> bool:
        """Check if not recording"""
        return self.type == GifStatus.Type.NONE
    
    def is_complete(self) -> bool:
        """Check if complete"""
        return self.type == GifStatus.Type.COMPLETE
    
    def is_error(self) -> bool:
        """Check if error"""
        return self.type == GifStatus.Type.ERROR
    
    def __repr__(self):
        if self.data:
            return f"GifStatus.{self.type.value}({self.data})"
        return f"GifStatus.{self.type.value}"


# ============================================================================
# In-Flight Buffer
# ============================================================================

@dataclass
class InFlight:
    """
    In-flight GPU buffer for async readback
    
    Equivalent to Rust's InFlight struct
    """
    buffer: any  # wgpu buffer or numpy array  # type: ignore
    ready: bool = False
    data: Optional[bytes] = None


# ============================================================================
# Color Quantization (NeuQuant equivalent)
# ============================================================================

class NeuQuant:
    """
    Neural network color quantization
    
    This is a simplified version. For production, use the `neuquant` package.
    """
    
    def __init__(self, sample_fac: int, colors: int, pixels: bytes):
        """
        Initialize NeuQuant
        
        Args:
            sample_fac: Sampling factor
            colors: Number of colors in palette
            pixels: RGBA pixel data
        """
        self.sample_fac = sample_fac
        self.n_colors = colors
        
        # Try to use the neuquant package if available
        try:
            import neuquant # type: ignore
            self.quantizer = neuquant.NeuQuant(pixels, sample_fac)
        except ImportError:
            # Fallback to PIL's quantization
            # Convert bytes to PIL Image for quantization
            n_pixels = len(pixels) // 4
            width = int(n_pixels ** 0.5)
            height = (n_pixels + width - 1) // width
            
            img = Image.frombytes('RGBA', (width, height), pixels)
            # Convert to P mode (palette) with specified colors
            self.quantized = img.convert('P', palette=Image.ADAPTIVE, colors=colors) # type: ignore
            self.palette_rgb = self.quantized.getpalette()[:colors * 3] # type: ignore
            self.quantizer = None
    
    def color_map_rgb(self) -> bytes:
        """
        Get RGB color palette
        
        Returns:
            Bytes of RGB palette (3 bytes per color)
        """
        if self.quantizer:
            return bytes(self.quantizer.get_palette())
        else:
            return bytes(self.palette_rgb)
    
    def index_of(self, pixel: List[int]) -> int:
        """
        Get palette index for a pixel
        
        Args:
            pixel: [R, G, B, A] pixel
        
        Returns:
            Index in palette
        """
        if self.quantizer:
            return self.quantizer.search(pixel[:3])
        else:
            # Simple nearest color search
            r, g, b = pixel[:3]
            best_idx = 0
            best_dist = float('inf')
            
            for i in range(0, len(self.palette_rgb), 3):
                pr = self.palette_rgb[i]
                pg = self.palette_rgb[i + 1]
                pb = self.palette_rgb[i + 2]
                
                dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i // 3
            
            return best_idx


# ============================================================================
# GIF Recorder
# ============================================================================

class GifRecorder:
    """
    GIF recorder with GPU texture readback
    
    Equivalent to Rust's GifRecorder struct
    """
    
    def __init__(self):
        """Initialize GIF recorder"""
        self.status = GifStatus.none()
        self.frames: List[bytes] = []  # Store raw RGBA frames
        self.palette: Optional[NeuQuant] = None
        self.frame_count = 0
        self.inflight: Optional[InFlight] = None
        self.lock = Lock()
        
        # GIF encoding settings
        self.width = GIF_RESOLUTION
        self.height = GIF_RESOLUTION
        self.frame_delay = int((100.0 / GIF_FRAMERATE) / GIF_SPEED)  # in 1/100 sec
    
    def is_recording(self) -> bool:
        """Check if recording"""
        return self.status.is_recording()
    
    def not_recording(self) -> bool:
        """Check if not recording"""
        return self.status.not_recording()
    
    def no_inflight(self) -> bool:
        """Check if no in-flight buffer"""
        return self.inflight is None
    
    def poll_inflight(self) -> Optional[bytes]:
        """
        Poll in-flight buffer for readback data
        
        Returns:
            RGBA pixel data if ready, None otherwise
        """
        if self.inflight is None:
            return None
        
        if self.inflight.ready and self.inflight.data:
            data = self.inflight.data
            self.inflight = None
            return data
        
        return None
    
    def try_write_frame(self) -> bool:
        """
        Try to write a frame if inflight data is ready
        
        Returns:
            True if frame was written
        """
        rgba = self.poll_inflight()
        if rgba is None:
            return False
        
        # Store the frame for later encoding
        self.frames.append(rgba)
        self.frame_count += 1
        
        return True
    
    def init_encoder(self, active_colors) -> None:
        """
        Initialize encoder with color palette
        
        Args:
            active_colors: List of SeedColor objects
        """
        try:
            # Extract RGBA colors from SeedColor objects
            colors = []
            for seed_color in active_colors:
                for component in seed_color.rgba:
                    colors.append(int(component * 256.0))
            
            colors_bytes = bytes(colors)
            
            # Create palette using NeuQuant
            self.palette = NeuQuant(
                GIF_PALETTE_SAMPLEFAC,
                256,
                colors_bytes
            )
            
            self.frame_count = 0
            self.frames = []
            self.status = GifStatus.recording()
            
        except Exception as e:
            self.status = GifStatus.error(f"Failed to initialize encoder: {e}")
            raise
    
    def finish(self, name: str) -> bool:
        """
        Finish recording and save GIF
        
        Args:
            name: Base filename (without extension)
        
        Returns:
            True if successful
        """
        if not self.status.is_recording():
            return False
        
        if not self.frames or self.palette is None:
            self.status = GifStatus.error("No frames or palette")
            return False
        
        try:
            # Convert frames to indexed color using palette
            pil_frames = []
            palette_rgb = list(self.palette.color_map_rgb())
            
            for rgba in self.frames:
                # Convert RGBA to indexed using palette
                indexed_pixels = []
                for i in range(0, len(rgba), 4):
                    pixel = rgba[i:i+4]
                    idx = self.palette.index_of(pixel) # type: ignore
                    indexed_pixels.append(idx)
                
                # Create PIL image from indexed pixels
                img = Image.new('P', (self.width, self.height))
                img.putpalette(palette_rgb)
                img.putdata(indexed_pixels)
                pil_frames.append(img)
            
            if not IS_WEB:
                # Desktop: Use file dialog
                try:
                    import tkinter as tk
                    from tkinter import filedialog
                    
                    root = tk.Tk()
                    root.withdraw()
                    
                    filepath = filedialog.asksaveasfilename(
                        title="Save GIF",
                        defaultextension=".gif",
                        filetypes=[("GIF files", "*.gif")],
                        initialfile=f"{name}.gif"
                    )
                    
                    if filepath:
                        # Save as animated GIF
                        pil_frames[0].save(
                            filepath,
                            save_all=True,
                            append_images=pil_frames[1:],
                            duration=self.frame_delay * 10,  # PIL uses milliseconds
                            loop=0,
                            optimize=False
                        )
                        self.status = GifStatus.complete(filepath)
                        print(f"GIF saved to: {filepath}")
                        return True
                    else:
                        self.status = GifStatus.none()
                        return False
                        
                except ImportError:
                    # Fallback: save to current directory
                    filepath = f"{name}.gif"
                    pil_frames[0].save(
                        filepath,
                        save_all=True,
                        append_images=pil_frames[1:],
                        duration=self.frame_delay * 10,
                        loop=0,
                        optimize=False
                    )
                    self.status = GifStatus.complete(filepath)
                    return True
            
            else:
                # Web: Save to bytes buffer and download
                buffer = io.BytesIO()
                pil_frames[0].save(
                    buffer,
                    format='GIF',
                    save_all=True,
                    append_images=pil_frames[1:],
                    duration=self.frame_delay * 10,
                    loop=0,
                    optimize=False
                )
                
                # Trigger download (would need JavaScript integration in Pyodide)
                self.status = GifStatus.complete()
                return True
        
        except Exception as e:
            self.status = GifStatus.error(f"Failed to save GIF: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def stop(self):
        """Stop recording and clear state"""
        self.status = GifStatus.none()
        self.frames = []
        self.palette = None
        self.frame_count = 0
        self.inflight = None


# ============================================================================
# ObamifyApp Integration
# ============================================================================

def get_color_image_data_cpu(app, device=None, queue=None) -> Optional[bytes]:
    """
    CPU fallback for getting image data
    
    Args:
        app: ObamifyApp instance
        device: wgpu device (ignored in CPU mode)
        queue: wgpu queue (ignored in CPU mode)
    
    Returns:
        RGBA pixel data as bytes
    """
    # This would need to be implemented based on your CPU rendering
    # For now, return None if GPU is not available
    if not app.use_gpu:
        print("Warning: CPU image readback not implemented")
        return None
    
    return None


def get_color_image_data_gpu(app, device, queue) -> bool:
    """
    GPU version: Start async readback of color texture
    
    Args:
        app: ObamifyApp instance
        device: wgpu device
        queue: wgpu queue
    
    Returns:
        True if readback started successfully
    """
    try:
        import wgpu
        
        width = app.size[0]
        height = app.size[1]
        bpp = 4  # RGBA8
        unpadded_bytes_per_row = width * bpp
        align = 256  # wgpu.COPY_BYTES_PER_ROW_ALIGNMENT
        padded_bytes_per_row = ((unpadded_bytes_per_row + align - 1) // align) * align
        buffer_size = padded_bytes_per_row * height
        
        # Create staging buffer
        readback = device.create_buffer(
            size=buffer_size,
            usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
            mapped_at_creation=False,
            label="color readback"
        )
        
        # Encode copy
        encoder = device.create_command_encoder(
            label="copy color_tex -> buffer"
        )
        
        encoder.copy_texture_to_buffer(
            {
                "texture": app.color_tex,
                "mip_level": 0,
                "origin": (0, 0, 0)
            },
            {
                "buffer": readback,
                "offset": 0,
                "bytes_per_row": padded_bytes_per_row,
                "rows_per_image": height
            },
            {
                "width": width,
                "height": height,
                "depth": 1
            }
        )
        
        queue.submit([encoder.finish()])
        
        # Set up async callback
        inflight = InFlight(buffer=readback)
        
        def on_mapped(result):
            """Callback when buffer is mapped"""
            if result:  # Success
                # Read the data
                mapped = readback.read_mapped()
                
                # Remove padding
                rgba = bytearray()
                for y in range(height):
                    start = y * padded_bytes_per_row
                    end = start + unpadded_bytes_per_row
                    rgba.extend(mapped[start:end])
                
                readback.unmap()
                
                inflight.ready = True
                inflight.data = bytes(rgba)
        
        # Map buffer async
        readback.map_read_async(callback=on_mapped)
        
        app.gif_recorder.inflight = inflight
        return True
        
    except Exception as e:
        print(f"Error starting GPU readback: {e}")
        import traceback
        traceback.print_exc()
        return False


# Add method to ObamifyApp (this would be in app.py)
def add_to_obamify_app():
    """
    This shows the method that should be added to ObamifyApp
    
    In your app.py, add this method to the ObamifyApp class:
    """
    code = '''
    def get_color_image_data(self, device=None, queue=None):
        """
        Get color image data from GPU or CPU
        
        Args:
            device: wgpu device (for GPU mode)
            queue: wgpu queue (for GPU mode)
        
        Returns:
            True if readback started/completed successfully
        """
        if self.use_gpu and device and queue:
            from .gif_recorder import get_color_image_data_gpu
            return get_color_image_data_gpu(self, device, queue)
        else:
            from .gif_recorder import get_color_image_data_cpu
            data = get_color_image_data_cpu(self, device, queue)
            if data:
                # For CPU mode, data is immediate
                inflight = InFlight(buffer=None, ready=True, data=data)
                self.gif_recorder.inflight = inflight
                return True
            return False
    '''
    return code


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    from dataclasses import dataclass
    
    @dataclass
    class SeedColor:
        rgba: Tuple[float, float, float, float]
    
    # Test GIF recorder
    recorder = GifRecorder()
    
    print(f"Initial status: {recorder.status}")
    print(f"Is recording: {recorder.is_recording()}")
    
    # Create some test colors
    test_colors = [
        SeedColor(rgba=(1.0, 0.0, 0.0, 1.0)),
        SeedColor(rgba=(0.0, 1.0, 0.0, 1.0)),
        SeedColor(rgba=(0.0, 0.0, 1.0, 1.0)),
    ]
    
    # Initialize encoder
    try:
        recorder.init_encoder(test_colors)
        print(f"Encoder initialized: {recorder.status}")
    except Exception as e:
        print(f"Failed to initialize: {e}")
    
    # Create some test frames
    for i in range(10):
        # Simulate frame data (red gradient)
        frame_data = bytes([
            i * 25, 0, 0, 255
        ] * (GIF_RESOLUTION * GIF_RESOLUTION))
        
        recorder.frames.append(frame_data)
        recorder.frame_count += 1
    
    print(f"Added {recorder.frame_count} frames")
    
    # Try to finish
    # recorder.finish("test_output")
    
    print("Test complete!")