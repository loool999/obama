import sys
import os
import logging
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np
import threading
import queue as queue_module
from scipy.spatial import cKDTree  # type: ignore

# Initialize logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class ObamifyGUI:
    """Fast Tkinter GUI for ObamifyApp"""
    
    def __init__(self):
        """Initialize the GUI"""
        self.root = tk.Tk()
        self.root.title("Obamify")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)
        
        self.app = None
        self.loading = True
        
        # Fast rendering cache
        self.last_render = None
        self.render_lock = threading.Lock()
        self.need_render = False
        
        self.create_ui()
        self.show_loading()
        
        # Create app in background
        threading.Thread(target=self.create_app_thread, daemon=True).start()
        
        self.running = True
        self.update_loop()
    
    def show_loading(self):
        """Show loading screen"""
        self.canvas.delete('all')
        self.canvas.create_text(
            400, 300,
            text="Loading Obamify...",
            fill='white',
            font=('Arial', 16, 'bold'),
            tags='loading'
        )
    
    def create_ui(self):
        """Create UI"""
        # Main paned window
        paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashwidth=5)
        paned.pack(fill=tk.BOTH, expand=True)
        
        # Left panel
        left = ttk.Frame(paned, width=250)
        paned.add(left, minsize=200)
        
        # Title
        title_frame = ttk.Frame(left)
        title_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        ttk.Label(title_frame, text="🎨 Obamify", font=('Arial', 16, 'bold')).pack()
        
        self.status_label = ttk.Label(title_frame, text="Loading...", foreground='blue')
        self.status_label.pack(pady=5)
        
        # Controls
        controls = ttk.LabelFrame(left, text="Controls", padding=10)
        controls.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        
        self.play_btn = ttk.Button(controls, text="▶ Play", command=self.toggle_play, state='disabled')
        self.play_btn.pack(fill=tk.X, pady=2)
        
        self.reset_btn = ttk.Button(controls, text="↻ Reset", command=self.reset, state='disabled')
        self.reset_btn.pack(fill=tk.X, pady=2)
        
        self.switch_btn = ttk.Button(controls, text="⇄ Switch", command=self.switch, state='disabled')
        self.switch_btn.pack(fill=tk.X, pady=2)
        
        # Speed control
        speed_frame = ttk.Frame(controls)
        speed_frame.pack(fill=tk.X, pady=5)
        ttk.Label(speed_frame, text="Speed:").pack(side=tk.LEFT)
        self.speed_var = tk.IntVar(value=1)
        speed_slider = ttk.Scale(speed_frame, from_=1, to=5, variable=self.speed_var, orient=tk.HORIZONTAL)
        speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        # Info
        info = ttk.LabelFrame(left, text="Info", padding=10)
        info.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.info_text = tk.Text(info, width=25, height=15, font=('Consolas', 9), wrap=tk.WORD)
        self.info_text.pack(fill=tk.BOTH, expand=True)
        
        # Right panel - Canvas
        right = ttk.Frame(paned)
        paned.add(right, minsize=400)
        
        canvas_frame = ttk.LabelFrame(right, text="Voronoi Animation", padding=5)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.canvas = tk.Canvas(canvas_frame, bg='#1e1e1e', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.canvas_image = None
        self.canvas_image_id = None
    
    def create_app_thread(self):
        """Create app in background"""
        class MockContext:
            storage = None
        
        try:
            logging.info("Creating ObamifyApp...")
            os.environ['OBAMIFY_NO_GPU'] = 'true'
            
            from obamify import ObamifyApp
            self.app = ObamifyApp(MockContext())
            
            logging.info("✓ App ready!")
            self.root.after(0, self.on_ready)
            
        except Exception as e:
            logging.error(f"Failed: {e}", exc_info=True)
            self.root.after(0, lambda: self.on_error(e))
    
    def on_ready(self):
        """App is ready"""
        self.loading = False
        self.canvas.delete('loading')
        
        self.play_btn.config(state='normal')
        self.reset_btn.config(state='normal')
        self.switch_btn.config(state='normal')
        
        self.status_label.config(text="✓ Ready", foreground='green')
        self.update_info()
        
        # Pre-render first frame
        self.render_frame()
        
        logging.info("App initialized successfully!")
    
    def on_error(self, error):
        """App failed"""
        self.loading = False
        self.canvas.delete('loading')
        self.status_label.config(text="✗ Error", foreground='red')
        self.canvas.create_text(400, 300, text=f"Error:\n{error}", fill='red', font=('Arial', 12))
    
    def update_info(self):
        """Update info panel"""
        if not self.app:
            return
        
        info = [
            f"Frame: {self.app.frame_count}",
            f"Seeds: {len(self.app.seeds)}",
            f"Size: {self.app.size[0]}x{self.app.size[1]}",
            "",
            "Preset:",
        ]
        
        if self.app.presets:
            preset_name = self.app.presets[self.app.gui.current_preset].name
            info.append(f"  {preset_name}")
        
        if self.app.sim:
            info.extend(["", f"Cells: {len(self.app.sim.cells)}"])
        
        info.extend([
            "",
            f"Animating: {'Yes' if self.app.gui.animate else 'No'}",
            "",
            "Press Play to start!",
        ])
        
        self.info_text.delete('1.0', tk.END)
        self.info_text.insert('1.0', '\n'.join(info))
    
    def render_frame(self):
        """Render current frame - FAST version"""
        if not self.app or not self.app.seeds:
            return
        
        try:
            # Ultra-fast rendering using KDTree
            display_size = 400  # Good balance of speed/quality
            
            # Get seed positions
            seed_positions = np.array([[s.xy[0], s.xy[1]] for s in self.app.seeds], dtype=np.float32)
            
            # Get colors
            with self.app.colors_lock:
                colors = np.array([
                    [int(c.rgba[0] * 255), int(c.rgba[1] * 255), int(c.rgba[2] * 255)]
                    for c in self.app.colors
                ], dtype=np.uint8)
            
            # Create coordinate grid
            scale = display_size / self.app.size[0]
            x = np.linspace(0, self.app.size[0], display_size, dtype=np.float32)
            y = np.linspace(0, self.app.size[1], display_size, dtype=np.float32)
            xx, yy = np.meshgrid(x, y)
            pixels = np.stack([xx.ravel(), yy.ravel()], axis=1)
            
            # Use KDTree for fast nearest neighbor (MUCH faster!)
            tree = cKDTree(seed_positions)
            _, indices = tree.query(pixels, workers=-1)  # Use all CPU cores
            
            # Create image
            img_array = colors[indices].reshape(display_size, display_size, 3)
            
            # Convert to PIL Image (fix deprecation warning)
            img = Image.fromarray(img_array.astype(np.uint8))  # Remove 'RGB' parameter
            
            with self.render_lock:
                self.last_render = img
                self.need_render = True
            
        except Exception as e:
            logging.error(f"Render error: {e}")
    
    def display_frame(self):
        """Display the rendered frame on canvas"""
        with self.render_lock:
            if not self.need_render or self.last_render is None:
                return
            img = self.last_render
            self.need_render = False
        
        try:
            # Resize to canvas
            w = self.canvas.winfo_width()
            h = self.canvas.winfo_height()
            
            if w > 1 and h > 1:
                # Maintain aspect ratio
                size = min(w, h)
                img = img.resize((size, size), Image.Resampling.NEAREST)  # NEAREST is faster
            
            self.canvas_image = ImageTk.PhotoImage(img)
            
            if self.canvas_image_id is None:
                self.canvas_image_id = self.canvas.create_image(
                    w // 2, h // 2,
                    image=self.canvas_image,
                    anchor=tk.CENTER
                )
            else:
                self.canvas.itemconfig(self.canvas_image_id, image=self.canvas_image)
                self.canvas.coords(self.canvas_image_id, w // 2, h // 2)
        except Exception as e:
            logging.error(f"Display error: {e}")
    
    def toggle_play(self):
        """Toggle animation"""
        if self.app:
            self.app.gui.animate = not self.app.gui.animate
            self.play_btn.config(text="⏸ Pause" if self.app.gui.animate else "▶ Play")
    
    def reset(self):
        """Reset simulation"""
        if self.app:
            self.app.reset_sim()
            self.render_frame()
            self.display_frame()
    
    def switch(self):
        """Switch source and target"""
        if self.app and self.app.sim:
            self.app.sim.switch()
            self.app.gui.animate = True
            self.play_btn.config(text="⏸ Pause")
    
    def update_loop(self):
        """Main loop - optimized for speed"""
        if not self.running:
            return
        
        if self.app and not self.loading and self.app.gui.animate:
            try:
                # Update simulation multiple times per frame based on speed slider
                speed = self.speed_var.get()
                for _ in range(speed):
                    if self.app.sim and self.app.seeds:
                        self.app.sim.update(self.app.seeds, self.app.size[0])
                        self.app.frame_count += 1
                
                # Render every frame
                self.render_frame()
                self.display_frame()
                
                # Update info less frequently
                if self.app.frame_count % 30 == 0:
                    self.update_info()
                
            except Exception as e:
                logging.error(f"Update error: {e}", exc_info=True)
                self.app.gui.animate = False
                self.play_btn.config(text="▶ Play")
        
        # Display even when not animating
        elif self.app and not self.loading:
            self.display_frame()
        
        # 60 FPS
        self.root.after(16, self.update_loop)
    
    def run(self):
        """Run the app"""
        self.root.mainloop()
        self.running = False


def main():
    """Entry point"""
    try:
        app = ObamifyGUI()
        app.run()
        return 0
    except Exception as e:
        logging.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except KeyboardInterrupt:
        print("\nBye!")
        sys.exit(0)