import sys
import os
import logging

# Check if we're running in a web context
# In Python, we typically determine this at runtime rather than compile time
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'


if not IS_WEB:
    # Native version (using tkinter, or you could use Dear PyGui for egui-like experience)
    import tkinter as tk
    from tkinter import ttk
    from PIL import Image, ImageTk  # for icon handling
    
    def main():
        """Native desktop application entry point"""
        # Initialize logging (equivalent to env_logger::init())
        logging.basicConfig(
            level=logging.DEBUG if os.environ.get('DEBUG') else logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Import your ObamifyApp class
        from obamify import ObamifyApp
        
        # Create main window
        root = tk.Tk()
        root.title("obamify")
        root.geometry("1024x1024")
        root.minsize(400, 400)
        
        # Set window icon
        try:
            icon_path = os.path.join(
                os.path.dirname(__file__), 
                "assets", 
                "icon128.png"
            )
            if os.path.exists(icon_path):
                icon_image = Image.open(icon_path)
                icon_photo = ImageTk.PhotoImage(icon_image)
                root.iconphoto(True, icon_photo) # type: ignore
        except Exception as e:
            logging.error(f"Failed to load icon: {e}")
        
        # Create and initialize the app
        app = ObamifyApp(root)
        
        # Start the main loop
        root.mainloop()
        return 0

else:
    # Web version using Flask (or FastAPI)
    from flask import Flask, render_template, send_from_directory
    import asyncio
    
    flask_app = Flask(__name__)
    
    @flask_app.route('/')
    def index():
        """Serve the main HTML page with canvas"""
        return render_template('index.html')
    
    @flask_app.route('/static/<path:filename>')
    def serve_static(filename):
        """Serve static files"""
        return send_from_directory('static', filename)
    
    def start_app():
        """Start the web application"""
        import logging as log
        log.basicConfig(level=log.WARNING)
        
        print("Starting obamify web server...")
        
        # Import your ObamifyApp for web
        from obamify import ObamifyApp
        
        # In a real web app, you'd initialize your app state here
        # and handle it through API endpoints
        
        flask_app.run(
            host='0.0.0.0',
            port=int(os.environ.get('PORT', 5000)),
            debug=False
        )
    
    def main():
        """Web application entry point"""
        # Check if we're in a worker context (for Python, this might be a separate process)
        if os.environ.get('WORKER_MODE') == 'true':
            # Import worker functionality
            from obamify import worker_entry
            worker_entry()
            return 0
        
        # Otherwise, start the web app
        start_app()
        return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code if exit_code is not None else 0)
    except KeyboardInterrupt:
        print("\nShutting down...")
        sys.exit(0)
    except Exception as e:
        logging.error(f"Application error: {e}", exc_info=True)
        sys.exit(1)