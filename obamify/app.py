"""
obamify/app.py - Main application module
"""

import os
import queue
from typing import Optional, List, Tuple
from threading import RLock

# Conditional imports based on platform
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'

if not IS_WEB:
    import threading
    from uuid import uuid4 as Uuid

# Local imports
from . import calculate
from . import gif_recorder
from . import gui
from . import morph_sim
from . import preset
from .types import SeedPos, SeedColor, ParamsCommon, ParamsJfa

if IS_WEB:
    from .calculate.worker import worker_entry

# Constants
WG_SIZE_XY = 8
WG_SIZE_SEEDS = 256

if not IS_WEB:
    DEFAULT_RESOLUTION = 2048
else:
    DEFAULT_RESOLUTION = 1024

DRAWING_ALPHA = 0.5


class GuiMode:
    """Enumeration for GUI modes"""
    TRANSFORM = "transform"
    if not IS_WEB:
        DRAW = "draw"


class ObamifyApp:
    """Main Obamify application class"""
    
    def __init__(self, cc):
        """
        Initialize the Obamify application
        
        Args:
            cc: Creation context (framework-specific)
        """
        # ===== INITIALIZE EVERYTHING BEFORE GPU =====
        
        # Basic attributes
        self.size = (DEFAULT_RESOLUTION, DEFAULT_RESOLUTION)
        self.seed_count = 0
        
        # Collections (MUST be before GPU init!)
        self.seeds: List[SeedPos] = []
        self.colors_lock = RLock()
        self.colors: List[SeedColor] = []
        
        # Desktop-specific
        if not IS_WEB:
            self.pixeldata_lock = RLock()
            self.pixeldata = []
            self.stroke_count = 0
            self.current_drawing_id = 0
        
        # Textures and state
        self.egui_tex_id = None
        self.preview_image = None
        self.frame_count = 0
        
        # Recorder and simulation
        self.gif_recorder = gif_recorder.GifRecorder()
        self.sim = None
        
        # Communication channels
        if not IS_WEB:
            self.progress_queue = queue.Queue(maxsize=1)
        else:
            self.worker = None
            self.inbox = []
        
        # ===== NOW SAFE TO INIT GPU =====
        
        try:
            import wgpu
            self.use_gpu = True
            self._init_gpu(cc)
        except ImportError:
            self.use_gpu = False
            self._init_cpu(cc)
        
        # ===== AFTER GPU, LOAD PRESETS AND INIT SIM =====
        
        # Load presets
        self.presets = self._get_presets(cc)
        
        # Select random preset
        import random
        random_preset = random.randint(0, len(self.presets) - 1)
        
        # Initialize GUI state
        self.gui = gui.GuiState.default(self.presets, random_preset)
        
        # Initialize simulation
        seed_count, seeds, colors, sim = morph_sim.init_image(
            self.size[0], 
            self.presets[random_preset]
        )
        
        self.apply_sim_init(seed_count, seeds, colors, sim)
    
    def _init_gpu(self, cc):
        """Initialize GPU resources using wgpu-py"""
        import wgpu
        
        # Get device and queue
        self.adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self.device = self.adapter.request_device_sync()
        self.queue = self.device.queue
        
        # Create shader modules
        self._create_shaders()
        
        # Create textures
        self._create_textures()
        
        # Create buffers
        self._create_buffers()
        
        # Create pipelines
        self._create_pipelines()
        
        # Create bind groups
        self._create_bind_groups()
    
    def _init_cpu(self, cc):
        """Initialize CPU-only fallback"""
        # Use numpy for CPU processing
        self.color_texture = None
        self.ids_texture_a = None
        self.ids_texture_b = None
    
    def _create_shaders(self):
        """Create WGSL shader modules"""
        import wgpu
        
        # Load shader files
        shader_dir = os.path.join(os.path.dirname(__file__), 'shaders')
        
        try:
            with open(os.path.join(shader_dir, 'clear.wgsl')) as f:
                clear_shader = f.read()
            with open(os.path.join(shader_dir, 'seed.wgsl')) as f:
                seed_shader = f.read()
            with open(os.path.join(shader_dir, 'jfa.wgsl')) as f:
                jfa_shader = f.read()
            with open(os.path.join(shader_dir, 'shade.wgsl')) as f:
                shade_shader = f.read()
            
            self.clear_shader = self.device.create_shader_module(code=clear_shader)
            self.seed_shader = self.device.create_shader_module(code=seed_shader)
            self.jfa_shader = self.device.create_shader_module(code=jfa_shader)
            self.shade_shader = self.device.create_shader_module(code=shade_shader)
        except FileNotFoundError:
            print("Warning: Shader files not found, skipping shader creation")
    
    def _create_textures(self):
        """Create GPU textures"""
        import wgpu
        
        # ID textures (R32Uint)
        self.ids_a = self._make_ids_texture(self.size, "ids_a")
        self.ids_b = self._make_ids_texture(self.size, "ids_b")
        
        # Color texture (RGBA8Unorm)
        self.color_tex = self._make_color_texture(self.size, "color")
    
    def _make_ids_texture(self, size: Tuple[int, int], label: str):
        """Create an ID texture (R32Uint format)"""
        import wgpu
        
        texture = self.device.create_texture(
            size=(size[0], size[1], 1),
            format=wgpu.TextureFormat.r32uint,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.STORAGE_BINDING,
            label=label
        )
        return texture
    
    def _make_color_texture(self, size: Tuple[int, int], label: str):
        """Create a color texture (RGBA8Unorm format)"""
        import wgpu
        
        texture = self.device.create_texture(
            size=(size[0], size[1], 1),
            format=wgpu.TextureFormat.rgba8unorm,
            usage=(
                wgpu.TextureUsage.STORAGE_BINDING |
                wgpu.TextureUsage.TEXTURE_BINDING |
                wgpu.TextureUsage.COPY_SRC |
                wgpu.TextureUsage.COPY_DST
            ),
            label=label
        )
        return texture
    
    def _create_buffers(self):
        """Create GPU buffers"""
        import wgpu
        
        # Seed buffer
        seed_data = b''.join(s.to_bytes() for s in self.seeds) if self.seeds else b'\x00' * 8
        self.seed_buf = self.device.create_buffer_with_data(
            data=seed_data,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="seeds"
        )
        
        # Color buffer
        color_data = b''.join(c.to_bytes() for c in self.colors) if self.colors else b'\x00' * 16
        self.color_buf = self.device.create_buffer_with_data(
            data=color_data,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="colors"
        )
        
        # Params buffers
        params_common = ParamsCommon(
            width=self.size[0],
            height=self.size[1],
            n_seeds=self.seed_count
        )
        self.params_common_buf = self.device.create_buffer_with_data(
            data=params_common.to_bytes(),
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            label="params_common"
        )
        
        params_jfa = ParamsJfa(
            width=self.size[0],
            height=self.size[1],
            step=1
        )
        self.params_jfa_buf = self.device.create_buffer_with_data(
            data=params_jfa.to_bytes(),
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
            label="params_jfa"
        )
    
    def _create_pipelines(self):
        """Create compute pipelines"""
        # This would create the actual compute pipelines
        # Implementation depends on wgpu-py API
        pass
    
    def _create_bind_groups(self):
        """Create bind groups for shaders"""
        # This would create bind groups
        # Implementation depends on wgpu-py API
        pass
    
    def apply_sim_init(
        self,
        seed_count: int,
        seeds: List[SeedPos],
        colors: List[SeedColor],
        sim: morph_sim.Sim
    ):
        """Apply simulation initialization"""
        self.seed_count = seed_count
        self.seeds = seeds
        self.sim = sim
        
        with self.colors_lock:
            self.colors = colors
        
        if not IS_WEB:
            with self.pixeldata_lock:
                self.pixeldata = calculate.drawing_process.PixelData.init_canvas(
                    self.frame_count
                )
        
        if self.use_gpu:
            # Update GPU buffers
            self._create_buffers()
            self._create_bind_groups()
    
    def change_sim(self, source: preset.Preset, change_index: int):
        """Change the current simulation/preset"""
        seed_count, seeds, colors, sim = morph_sim.init_image(
            self.size[0], 
            source
        )
        self.apply_sim_init(seed_count, seeds, colors, sim)
        self.gui.current_preset = change_index
    
    if not IS_WEB:
        def canvas_sim(self, source: preset.UnprocessedPreset):
            """Initialize canvas simulation (desktop only)"""
            seed_count, seeds, colors, sim = morph_sim.init_canvas(
                self.size[0], 
                source
            )
            self.apply_sim_init(seed_count, seeds, colors, sim)
    
    def get_latest_msg(self) -> Optional[calculate.ProgressMsg]:
        """Get the latest progress message"""
        if IS_WEB:
            return self.inbox.pop() if self.inbox else None
        else:
            try:
                return self.progress_queue.get_nowait()
            except queue.Empty:
                return None
    
    if IS_WEB:
        def ensure_worker(self, ctx):
            """Ensure web worker is initialized (web only)"""
            if self.worker is not None:
                return
            
            # Create worker
            # This would use JavaScript interop in Pyodide/Brython
            pass
        
        def start_job(self, src: preset.UnprocessedPreset, settings):
            """Start a processing job in the worker"""
            if self.worker:
                # Send message to worker
                pass
    
    def run_gpu(self):
        """Run the GPU compute pipeline"""
        if not self.use_gpu:
            self._run_cpu()
            return
        
        import wgpu
        
        # Create command encoder
        encoder = self.device.create_command_encoder()
        
        # 1) Clear ID textures
        # 2) Seed splat
        # 3) JFA passes
        # 4) Shading
        
        # Submit commands
        self.queue.submit([encoder.finish()])
    
    def _run_cpu(self):
        """CPU fallback for GPU operations"""
        # Implement CPU-based voronoi computation using numpy
        pass
    
    def resize_textures(self, new_size: Tuple[int, int], rebuild_bg: bool = True):
        """Resize textures when resolution changes"""
        self.size = new_size
        
        if self.use_gpu:
            self._create_textures()
            self._create_buffers()
            if rebuild_bg:
                self._create_bind_groups()
        
        # Force re-registering the texture
        self.egui_tex_id = None
    
    def stop_recording_gif(self):
        """Stop GIF recording"""
        self.gif_recorder.stop()
        self.gui.animate = False
        self.resize_textures((DEFAULT_RESOLUTION, DEFAULT_RESOLUTION), False)
        self.reset_sim()
    
    def reset_sim(self):
        """Reset the simulation to current preset"""
        self.change_sim(
            self.presets[self.gui.current_preset],
            self.gui.current_preset
        )
    
    if not IS_WEB:
        def draw(
            self,
            last_mouse_pos: Optional[Tuple[float, float]],
            mousepos: Tuple[float, float]
        ):
            """Handle drawing on canvas (desktop only)"""
            stroke_id = self.stroke_count if last_mouse_pos else self.stroke_count + 1
            if not last_mouse_pos:
                self.stroke_count += 1
            
            last_pos = last_mouse_pos if last_mouse_pos else mousepos
            
            with self.colors_lock:
                for i, seed in enumerate(self.seeds):
                    sx, sy = seed.xy
                    dist = point_to_line_dist(
                        sx, sy,
                        last_pos[0], last_pos[1],
                        mousepos[0], mousepos[1]
                    )
                    
                    thickness = 30.0 if self.gui.drawing_color[3] == 0 else 50.0
                    transition = 10.0
                    
                    if dist < thickness + transition:
                        color = self.gui.drawing_color
                        alpha = min(1.0, (thickness + transition - dist) / transition) * color[3]
                        
                        # Blend colors
                        def blend(c1, c2, a):
                            return (1.0 - a) * c1 + a * c2
                        
                        self.colors[i].rgba = (
                            blend(self.colors[i].rgba[0], color[0], alpha),
                            blend(self.colors[i].rgba[1], color[1], alpha),
                            blend(self.colors[i].rgba[2], color[2], alpha),
                            self.colors[i].rgba[3]
                        )
                        
                        self.sim.cells[i].set_age(0) # type: ignore
                        self.sim.cells[i].set_dst_force(0.05 + (stroke_id * 0.004) ** 0.5) # type: ignore
                        self.sim.cells[i].set_stroke_id(stroke_id) # type: ignore
                        
                        with self.pixeldata_lock:
                            self.pixeldata[i] = calculate.drawing_process.PixelData(
                                stroke_id=stroke_id,
                                last_edited=self.frame_count
                            )
            
            # Update GPU buffer
            if self.use_gpu:
                self._create_buffers()
        
        def handle_drawing(self, ctx, ui, aspect: float):
            """Handle drawing interaction (desktop only)"""
            # Get mouse position and handle drawing
            pass
        
        def init_canvas(self):
            """Initialize canvas mode (desktop only)"""
            from PIL import Image
            import io
            
            # Load blank image
            blank_bytes = self._get_blank_image()
            blank = Image.open(io.BytesIO(blank_bytes)).convert('RGBA')
            
            settings = calculate.util.GenerationSettings.default(
                Uuid(), # type: ignore
                "canvas"
            )
            
            source = preset.UnprocessedPreset(
                name="canvas",
                width=blank.width,
                height=blank.height,
                source_img=list(blank.tobytes())
            )
            
            self.canvas_sim(source)
            self.gui.animate = True
            
            self.current_drawing_id += 1
            
            # Start processing thread
            thread = threading.Thread( # type: ignore
                target=self._drawing_thread,
                args=(source, settings, self.current_drawing_id),
                daemon=True
            )
            thread.start()
        
        def _drawing_thread(self, source, settings, my_id):
            """Thread for drawing processing"""
            try:
                calculate.drawing_process.drawing_process_genetic(
                    source,
                    settings,
                    self.progress_queue,
                    self.colors,
                    self.colors_lock,
                    self.pixeldata,
                    self.pixeldata_lock,
                    self.frame_count,
                    my_id,
                    lambda: self.current_drawing_id
                )
            except Exception as e:
                self.progress_queue.put(calculate.ProgressMsg.error(str(e)))
        
        @staticmethod
        def _get_blank_image():
            """Get blank canvas image bytes"""
            # Return embedded blank.png bytes
            blank_path = os.path.join(
                os.path.dirname(__file__),
                'calculate',
                'blank.png'
            )
            try:
                with open(blank_path, 'rb') as f:
                    return f.read()
            except FileNotFoundError:
                # Create a simple blank image
                from PIL import Image
                import io
                img = Image.new('RGB', (512, 512), color=(255, 255, 255))
                buf = io.BytesIO()
                img.save(buf, format='PNG')
                return buf.getvalue()
    
    def _get_presets(self, cc) -> List[preset.Preset]:
        """Load presets from storage or defaults"""
        # Try to load from storage
        if hasattr(cc, 'storage') and cc.storage:
            # Load from persistent storage
            stored = cc.storage.get('presets')
            if stored:
                return stored
        
        # Return default presets
        return get_presets()


def point_to_line_dist(
    px: float, py: float,
    x0: float, y0: float,
    x1: float, y1: float
) -> float:
    """Calculate distance from point to line segment"""
    dx = x1 - x0
    dy = y1 - y0
    
    if dx == 0.0 and dy == 0.0:
        # Point, not line segment
        return ((px - x0) ** 2 + (py - y0) ** 2) ** 0.5
    
    # Calculate t that minimizes distance
    t = ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy)
    
    if t < 0.0:
        # Beyond x0,y0 end
        return ((px - x0) ** 2 + (py - y0) ** 2) ** 0.5
    elif t > 1.0:
        # Beyond x1,y1 end
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
    else:
        # Projection falls on segment
        proj_x = x0 + t * dx
        proj_y = y0 + t * dy
        return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5


def get_presets() -> List[preset.Preset]:
    """Load built-in presets"""
    from PIL import Image
    import json
    
    preset_names = ["wisetree", "blackhole", "cat", "cat2", "colorful"]
    presets = []
    
    base_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'presets')
    
    for name in preset_names:
        preset_path = os.path.join(base_path, name)
        
        try:
            # Load source image
            img_path = os.path.join(preset_path, 'source.png')
            img = Image.open(img_path).convert('RGB')
            
            # Load assignments
            assignments_path = os.path.join(preset_path, 'assignments.json')
            with open(assignments_path, 'r') as f:
                assignments = json.load(f)
            
            presets.append(preset.Preset(
                inner=preset.UnprocessedPreset(
                    name=name,
                    width=img.width,
                    height=img.height,
                    source_img=list(img.tobytes())
                ),
                assignments=assignments
            ))
        except (FileNotFoundError, IOError) as e:
            print(f"Warning: Could not load preset '{name}': {e}")
            continue
    
    return presets if presets else [
        # Fallback: create a simple test preset
        preset.Preset(
            inner=preset.UnprocessedPreset(
                name="test",
                width=10,
                height=10,
                source_img=[255, 0, 0] * 100
            ),
            assignments=list(range(100))
        )
    ]