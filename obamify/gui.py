"""
obamify/gui.py - GUI state management and rendering
"""

import os
from typing import List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from enum import Enum
import threading
from uuid import UUID, uuid4

from PIL import Image, ImageFilter

# Check if we're in web mode
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'

# Import calculate for progress messages
try:
    from .calculate import ProgressMsg, GenerationSettings
    from .calculate.util import CropScale, Algorithm
    from .preset import Preset, UnprocessedPreset
    from .gif_recorder import (
        GIF_FRAMERATE, 
        GIF_NUM_FRAMES, 
        GIF_RESOLUTION, 
        GifStatus
    )
except ImportError:
    # Fallback for when running as script
    from calculate import ProgressMsg, GenerationSettings # type: ignore
    from calculate.util import CropScale, Algorithm # type: ignore
    from preset import Preset, UnprocessedPreset # type: ignore
    from gif_recorder import (
        GIF_FRAMERATE,
        GIF_NUM_FRAMES,
        GIF_RESOLUTION,
        GifStatus
    )


# Constants
if not IS_WEB:
    DRAWING_ALPHA = 0.5


# ============================================================================
# GUI Mode Enum
# ============================================================================

class GuiMode(Enum):
    """GUI mode enumeration"""
    TRANSFORM = "transform"
    if not IS_WEB:
        DRAW = "draw"


# ============================================================================
# GUI Image Cache
# ============================================================================

@dataclass
class GuiImageCache:
    """
    Cache for GUI preview images
    
    Equivalent to Rust's GuiImageCache
    """
    source_preview: Optional[Any] = None  # Texture handle
    target_preview: Optional[Any] = None  # Texture handle
    overlap_preview: Optional[Any] = None  # Texture handle
    
    def clear(self):
        """Clear all cached images"""
        self.source_preview = None
        self.target_preview = None
        self.overlap_preview = None


# ============================================================================
# GUI State
# ============================================================================

@dataclass
class GuiState:
    """
    Main GUI state container
    
    Equivalent to Rust's GuiState struct
    """
    # Mode
    mode: GuiMode = GuiMode.TRANSFORM
    
    # Animation
    animate: bool = True
    
    # Presets
    presets: List[Preset] = field(default_factory=list)
    current_preset: int = 0
    
    # Modal state
    show_progress_modal: Optional[UUID] = None
    last_progress: float = 0.0
    process_cancelled: bool = False
    
    # Configuration
    configuring_generation: Optional[Tuple[Image.Image, GenerationSettings, GuiImageCache]] = None
    
    # Desktop-only fields
    if not IS_WEB:
        last_mouse_pos: Optional[Tuple[float, float]] = None
        drawing_color: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, DRAWING_ALPHA) # type: ignore
    
    @staticmethod
    def default(presets: List[Preset], current_preset: int = 0) -> 'GuiState':
        """
        Create default GUI state
        
        Args:
            presets: List of available presets
            current_preset: Index of current preset
        
        Returns:
            New GuiState instance
        """
        state = GuiState()
        state.presets = presets
        state.current_preset = current_preset
        state.animate = True
        state.mode = GuiMode.TRANSFORM
        state.show_progress_modal = None
        state.last_progress = 0.0
        state.process_cancelled = False
        state.configuring_generation = None
        
        if not IS_WEB:
            state.last_mouse_pos = None
            state.drawing_color = (0.0, 0.0, 0.0, DRAWING_ALPHA)
        
        return state
    
    def show_progress_modal_fn(self, id: UUID):
        """Show progress modal"""
        self.show_progress_modal = id
        if IS_WEB:
            hide_icons()
    
    def hide_progress_modal_fn(self):
        """Hide progress modal"""
        self.show_progress_modal = None
        if IS_WEB:
            show_icons()


# ============================================================================
# Web-specific functions
# ============================================================================

if IS_WEB:
    def show_icons():
        """Show bottom-left icons (web only)"""
        try:
            from js import document # type: ignore
            icons = document.querySelector('.bottom-left-icons')
            if icons:
                print("showing icons")
                icons.style.display = 'flex'
        except:
            pass
    
    def hide_icons():
        """Hide bottom-left icons (web only)"""
        try:
            from js import document # type: ignore
            icons = document.querySelector('.bottom-left-icons')
            if icons:
                print("hiding icons")
                icons.style.display = 'none'
        except:
            pass


# ============================================================================
# Image Processing Helpers
# ============================================================================

def ensure_reasonable_size(img: Image.Image) -> Image.Image:
    """
    Ensure image is a reasonable size for processing
    
    Args:
        img: PIL Image
    
    Returns:
        Resized image if needed
    """
    max_side = 512
    w, h = img.size
    
    if w <= max_side and h <= max_side:
        return img
    
    scale = min(max_side / w, max_side / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def blend_rgb_images(a: Image.Image, b: Image.Image, alpha: float) -> Image.Image:
    """
    Blend two RGB images with high-frequency preservation
    
    Args:
        a: First image
        b: Second image
        alpha: Blend factor (0.0 to 1.0)
    
    Returns:
        Blended image
    """
    if a.size != b.size:
        raise ValueError("Images must have same dimensions")
    
    # Ensure RGB mode
    if a.mode != 'RGB':
        a = a.convert('RGB')
    if b.mode != 'RGB':
        b = b.convert('RGB')
    
    w, h = a.size
    k = max(0.0, min(1.0, alpha))
    sigma = 1.5
    
    # Apply blur
    a_blur = a.filter(ImageFilter.GaussianBlur(sigma))
    b_blur = b.filter(ImageFilter.GaussianBlur(sigma))
    
    # Convert to arrays for processing
    import numpy as np
    
    pa = np.array(a, dtype=np.float32)
    pb = np.array(b, dtype=np.float32)
    ga = np.array(a_blur, dtype=np.float32)
    gb = np.array(b_blur, dtype=np.float32)
    
    # Calculate low-frequency and high-frequency components
    l = 0.5 * (ga + gb)
    ha = pa - ga
    hb = pb - gb
    
    # Blend
    result = l + k * (ha + hb)
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return Image.fromarray(result, 'RGB')


def get_default_preset_name(filename: str) -> str:
    """
    Get default preset name from filename
    
    Args:
        filename: Original filename
    
    Returns:
        Sanitized preset name
    """
    name = filename
    
    # Remove extension
    if '.' in name:
        name = name.rsplit('.', 1)[0]
    
    # Default if empty
    if not name:
        name = "untitled"
    
    # Truncate if too long
    if len(name) > 20:
        name = name[:20]
    
    return name


# ============================================================================
# File Dialog Helpers
# ============================================================================

def prompt_image(
    title: str,
    app: Any,
    callback: Callable[[str, Image.Image, Any], None]
):
    """
    Prompt user to select an image file
    
    Args:
        title: Dialog title
        app: ObamifyApp instance
        callback: Function to call with (name, image, app)
    """
    if IS_WEB:
        # Web version - would need JavaScript integration
        print(f"Web file dialog: {title}")
        # In Pyodide, you'd use JavaScript interop here
        pass
    else:
        # Desktop version using tkinter
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()
            
            filepath = filedialog.askopenfilename(
                title=title,
                filetypes=[
                    ("Image files", "*.png *.jpg *.jpeg *.webp"),
                    ("All files", "*.*")
                ]
            )
            
            if filepath:
                name = get_default_preset_name(os.path.basename(filepath))
                img = Image.open(filepath).convert('RGB')
                callback(name, img, app)
                
        except Exception as e:
            print(f"Error opening file dialog: {e}")


# ============================================================================
# GUI Update Logic (Framework-Agnostic)
# ============================================================================

class GuiController:
    """
    Controller for GUI updates
    
    This provides the logic that would go in the egui update() method,
    but in a framework-agnostic way.
    """
    
    def __init__(self, app):
        """
        Initialize GUI controller
        
        Args:
            app: ObamifyApp instance
        """
        self.app = app
    
    def update(self, ctx=None, frame=None):
        """
        Main update loop
        
        Args:
            ctx: GUI context (framework-specific)
            frame: Frame context (framework-specific)
        """
        # Handle progress messages
        self.handle_progress_messages()
        
        # Update simulation if animating
        if self.app.gui.animate:
            if self.app.gif_recorder.is_recording():
                self.update_gif_recording()
            else:
                self.update_simulation()
        
        # Update GPU if needed
        if self.app.use_gpu:
            self.app.run_gpu()
    
    def handle_progress_messages(self):
        """Handle incoming progress messages"""
        while True:
            msg = self.app.get_latest_msg()
            if msg is None:
                break
            
            if msg.is_complete():
                # Processing complete
                result = msg.get_result()
                if result and 'preset' in result:
                    new_preset = result['preset']
                    self.app.preview_image = None
                    self.app.gui.presets.append(new_preset)
                    self.app.change_sim(new_preset, len(self.app.gui.presets) - 1)
                    self.app.gui.animate = True
                    self.app.gui.hide_progress_modal_fn()
            
            elif msg.is_progress():
                # Progress update
                percentage = msg.get_percentage()
                if percentage:
                    self.app.gui.last_progress = percentage / 100.0
            
            elif msg.is_error():
                # Error occurred
                error = msg.get_error()
                print(f"Processing error: {error}")
                self.app.gui.hide_progress_modal_fn()
            
            elif msg.is_cancelled():
                # Processing cancelled
                self.app.preview_image = None
                self.app.gui.hide_progress_modal_fn()
            
            elif msg.is_status():
                # Status update with assignments
                details = msg.data
                if 'assignments' in details:
                    self.app.sim.set_assignments(
                        details['assignments'],
                        self.app.size[0]
                    )
    
    def update_simulation(self):
        """Update the morphing simulation"""
        self.app.sim.update(self.app.seeds, self.app.size[0])
        
        # Update GPU buffers if needed
        if self.app.use_gpu:
            # Would update seed buffer here
            pass
    
    def update_gif_recording(self):
        """Update GIF recording process"""
        device = None  # Would get from frame in real implementation
        queue = None
        
        if self.app.gif_recorder.no_inflight():
            # Start reading frame
            try:
                self.app.get_color_image_data(device, queue)
            except Exception as e:
                self.app.gif_recorder.status = GifStatus.error(str(e))
                return
        
        # Try to write frame
        try:
            wrote_frame = self.app.gif_recorder.try_write_frame()
            
            if wrote_frame:
                # Advance simulation
                for _ in range(60 // GIF_FRAMERATE):
                    self.app.sim.update(self.app.seeds, self.app.size[0])
                
                self.app.gif_recorder.frame_count += 1
                
                if self.app.gif_recorder.frame_count >= GIF_NUM_FRAMES:
                    # Finish recording
                    if not self.app.gif_recorder.finish(self.app.sim.name()):
                        # Cancelled
                        self.app.stop_recording_gif()
                    
                    self.app.gui.animate = False
                else:
                    # Queue next frame
                    try:
                        self.app.get_color_image_data(device, queue)
                    except Exception as e:
                        self.app.gif_recorder.status = GifStatus.error(str(e))
        
        except Exception as e:
            self.app.gif_recorder.status = GifStatus.error(str(e))
            self.app.gui.animate = False


# ============================================================================
# Drawing Mode Helpers (Desktop Only)
# ============================================================================

if not IS_WEB:
    # Preset drawing colors
    DRAWING_COLORS = [
        ("black", 0x000000),
        ("a", 0x86d9e3),
        ("b", 0x383232),
        ("c", 0xD49976),
        ("d", 0x793025),
    ]
    
    def hex_to_rgba(hex_color: int, alpha: float = 0.5) -> Tuple[float, float, float, float]:
        """
        Convert hex color to RGBA tuple
        
        Args:
            hex_color: Color as 0xRRGGBB
            alpha: Alpha value
        
        Returns:
            (r, g, b, a) tuple with values 0.0-1.0
        """
        r = ((hex_color >> 16) & 0xFF) / 255.0
        g = ((hex_color >> 8) & 0xFF) / 255.0
        b = (hex_color & 0xFF) / 255.0
        return (r, g, b, alpha)
    
    def handle_drawing_keyboard(gui_state: GuiState, key_num: int):
        """
        Handle keyboard input for drawing color selection
        
        Args:
            gui_state: GUI state
            key_num: Number key pressed (1-5)
        """
        if 1 <= key_num <= len(DRAWING_COLORS):
            _, hex_color = DRAWING_COLORS[key_num - 1]
            gui_state.drawing_color = hex_to_rgba(hex_color, DRAWING_ALPHA)


# ============================================================================
# Configuration Dialog Helpers
# ============================================================================

class ConfigurationDialog:
    """
    Helper class for configuration dialog state
    """
    
    def __init__(
        self,
        source_img: Image.Image,
        settings: GenerationSettings
    ):
        """
        Initialize configuration dialog
        
        Args:
            source_img: Source image
            settings: Generation settings
        """
        self.source_img = source_img
        self.settings = settings
        self.cache = GuiImageCache()
    
    def update_source_preview(self):
        """Update source image preview"""
        self.cache.source_preview = None
    
    def update_target_preview(self):
        """Update target image preview"""
        self.cache.target_preview = None
    
    def update_overlap_preview(self):
        """Update overlap preview"""
        self.cache.overlap_preview = None
    
    def get_source_preview(self, size: int = 128) -> Image.Image:
        """
        Get source image preview
        
        Args:
            size: Preview size
        
        Returns:
            Preview image
        """
        if self.cache.source_preview is None:
            self.cache.source_preview = self.settings.source_crop_scale.apply(
                self.source_img,
                size
            )
        return self.cache.source_preview
    
    def get_target_preview(self, size: int = 128) -> Image.Image:
        """
        Get target image preview
        
        Args:
            size: Preview size
        
        Returns:
            Preview image
        """
        if self.cache.target_preview is None:
            target = self.settings.get_raw_target()
            self.cache.target_preview = self.settings.target_crop_scale.apply(
                target,
                size
            )
        return self.cache.target_preview
    
    def get_overlap_preview(self, size: int = 64, blend: float = 0.5) -> Image.Image:
        """
        Get overlap preview
        
        Args:
            size: Preview size
            blend: Blend factor
        
        Returns:
            Blended preview image
        """
        if self.cache.overlap_preview is None:
            src = self.settings.source_crop_scale.apply(self.source_img, size)
            tgt = self.settings.target_crop_scale.apply(
                self.settings.get_raw_target(),
                size
            )
            self.cache.overlap_preview = blend_rgb_images(src, tgt, blend)
        return self.cache.overlap_preview


# ============================================================================
# Example Integration with a GUI Framework
# ============================================================================

def create_gui_example():
    """
    Example of how to integrate with a GUI framework
    
    This shows the structure you'd use with tkinter, PyQt, etc.
    """
    
    code = '''
# Example with tkinter:

import tkinter as tk
from tkinter import ttk
from obamify import ObamifyApp
from obamify.gui import GuiController

class ObamifyGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Obamify")
        
        # Create app
        class MockContext:
            storage = None
        
        self.app = ObamifyApp(MockContext())
        self.controller = GuiController(self.app)
        
        # Create UI
        self.create_ui()
        
        # Start update loop
        self.update_loop()
    
    def create_ui(self):
        # Top controls
        controls = ttk.Frame(self.root)
        controls.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        if self.app.gui.mode == GuiMode.TRANSFORM:
            ttk.Button(
                controls,
                text="Play Transformation",
                command=self.on_play_clicked
            ).pack(side=tk.LEFT, padx=2)
            
            ttk.Button(
                controls,
                text="Switch Target",
                command=self.on_switch_clicked
            ).pack(side=tk.LEFT, padx=2)
            
            ttk.Button(
                controls,
                text="Reload",
                command=self.on_reload_clicked
            ).pack(side=tk.LEFT, padx=2)
        
        # Canvas for rendering
        self.canvas = tk.Canvas(self.root, bg='black')
        self.canvas.pack(fill=tk.BOTH, expand=True)
    
    def update_loop(self):
        # Update app state
        self.controller.update()
        
        # Update display
        self.render()
        
        # Schedule next update
        self.root.after(16, self.update_loop)  # ~60 FPS
    
    def render(self):
        # Render current frame to canvas
        # Would display self.app's color texture here
        pass
    
    def on_play_clicked(self):
        self.app.gui.animate = True
    
    def on_switch_clicked(self):
        if self.app.gui.animate:
            self.app.sim.switch()
    
    def on_reload_clicked(self):
        self.app.reset_sim()
        self.app.gui.animate = False
    
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    app = ObamifyGUI()
    app.run()
    '''
    
    return code


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    print("GUI module loaded")
    
    # Test GUI state
    from .preset import Preset, UnprocessedPreset
    
    test_presets = [
        Preset(
            inner=UnprocessedPreset(
                name=f"test{i}",
                width=100,
                height=100,
                source_img=[255, 0, 0] * (100 * 100)
            ),
            assignments=list(range(100 * 100))
        )
        for i in range(3)
    ]
    
    gui = GuiState.default(test_presets, 0)
    print(f"GUI state created with {len(gui.presets)} presets")
    print(f"Mode: {gui.mode}")
    print(f"Animate: {gui.animate}")
    
    # Test image blending
    img_a = Image.new('RGB', (100, 100), (255, 0, 0))
    img_b = Image.new('RGB', (100, 100), (0, 0, 255))
    
    blended = blend_rgb_images(img_a, img_b, 0.5)
    print(f"Blended image size: {blended.size}")
    
    print("\n✓ GUI module tests passed!")
    
    # Show example integration
    print("\nExample GUI integration:")
    print(create_gui_example())