"""
obamify/app/calculate/worker.py - Web worker entry point
"""

import os
import json
from typing import Callable, Any
from dataclasses import dataclass
from enum import Enum

# Check if we're in a web/Pyodide environment
IS_WEB = os.environ.get('OBAMIFY_WEB_MODE', 'false').lower() == 'true'

if IS_WEB:
    try:
        from js import self as worker_self, postMessage # type: ignore
        import pyodide # type: ignore
        HAS_PYODIDE = True
    except ImportError:
        HAS_PYODIDE = False
else:
    HAS_PYODIDE = False

from dataclasses import asdict
from ..preset import UnprocessedPreset
from .util import GenerationSettings
from . import process as process_module
from .progress_msg import ProgressMsg


@dataclass
class WorkerReqProcess:
    """Process request type"""
    source: UnprocessedPreset
    settings: GenerationSettings


class WorkerReq:
    """
    Worker request enum
    
    Equivalent to Rust's:
    enum WorkerReq {
        Process { source, settings }
    }
    """
    
    def __init__(self, req_type: str, **kwargs):
        self.req_type = req_type
        self.data = kwargs
    
    @staticmethod
    def process(source: UnprocessedPreset, settings: GenerationSettings):
        """Create a Process request"""
        return WorkerReq('Process', source=source, settings=settings)
    
    def to_dict(self):
        """Serialize to dictionary"""
        result = {'type': self.req_type}
        if self.req_type == 'Process':
            result['source'] = self.data['source'].to_dict()
            result['settings'] = self.data['settings'].to_dict()
        return result
    
    @staticmethod
    def from_dict(data: dict):
        """Deserialize from dictionary"""
        req_type = data.get('type')
        if req_type == 'Process':
            source = UnprocessedPreset.from_dict(data['source'])
            settings = GenerationSettings.from_dict(data['settings'])
            return WorkerReq.process(source, settings)
        else:
            raise ValueError(f"Unknown request type: {req_type}")
    
    def to_json(self):
        """Serialize to JSON string"""
        return json.dumps(self.to_dict())
    
    @staticmethod
    def from_json(json_str: str):
        """Deserialize from JSON string"""
        return WorkerReq.from_dict(json.loads(json_str))


# ============================================================================
# Web Worker Entry Point (Pyodide/Web)
# ============================================================================

if IS_WEB and HAS_PYODIDE:
    def worker_entry(): # type: ignore
        """
        Web worker entry point for Pyodide
        
        Equivalent to Rust's worker_entry() function
        """
        from js import self as global_self # type: ignore
        
        def handle_message(event):
            """Handle incoming messages from main thread"""
            try:
                # Deserialize the request
                data = event.data.to_py()
                req = WorkerReq.from_dict(data)
                
            except Exception as err:
                # Send error message back
                error_msg = ProgressMsg.error(f"bad req: {err}")
                global_self.postMessage(error_msg.to_dict())
                return
            
            # Handle the request
            if req.req_type == 'Process':
                source = req.data['source']
                settings = req.data['settings']
                
                # Create progress sink that posts messages back to main thread
                def sink(msg: ProgressMsg):
                    """Send progress message to main thread"""
                    try:
                        global_self.postMessage(msg.to_dict())
                    except Exception as e:
                        print(f"Failed to post message: {e}")
                
                # Run the processing
                try:
                    process_module.process(source, settings, sink) # type: ignore
                except Exception as e:
                    sink(ProgressMsg.error(str(e)))
        
        # Set the message handler
        global_self.onmessage = handle_message
        
        # Signal that worker is ready
        global_self.postMessage({'type': 'ready'})

# ============================================================================
# Desktop Worker Entry Point (Threading)
# ============================================================================

else:
    import threading
    import queue
    
    class DesktopWorker:
        """
        Desktop worker using threading
        
        Provides similar interface to web worker but uses threading
        """
        
        def __init__(self):
            self.inbox = queue.Queue()
            self.outbox = queue.Queue()
            self.thread = None
            self.running = False
        
        def start(self):
            """Start the worker thread"""
            if self.thread and self.thread.is_alive():
                return
            
            self.running = True
            self.thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.thread.start()
        
        def stop(self):
            """Stop the worker thread"""
            self.running = False
            if self.thread:
                self.inbox.put(None)  # Sentinel to break loop
                self.thread.join(timeout=1.0)
        
        def post_message(self, req: WorkerReq):
            """Send a request to the worker"""
            if not self.running:
                self.start()
            self.inbox.put(req)
        
        def get_message(self, timeout=0.1) -> ProgressMsg:
            """Get a progress message from the worker"""
            try:
                return self.outbox.get(timeout=timeout)
            except queue.Empty: 
                return None # type: ignore
        
        def _worker_loop(self):
            """Main worker loop"""
            while self.running:
                try:
                    # Get request from inbox
                    req = self.inbox.get(timeout=0.1)
                    
                    if req is None:
                        # Sentinel value to stop
                        break
                    
                    # Handle the request
                    self._handle_request(req)
                    
                except queue.Empty:
                    continue
                except Exception as e:
                    error_msg = ProgressMsg.error(f"Worker error: {e}")
                    self.outbox.put(error_msg)
        
        def _handle_request(self, req: WorkerReq):
            """Handle a worker request"""
            if req.req_type == 'Process':
                source = req.data['source']
                settings = req.data['settings']
                
                # Create progress sink
                def sink(msg: ProgressMsg):
                    self.outbox.put(msg)
                
                # Run processing
                try:
                    process_module.process(source, settings, sink) # type: ignore
                except Exception as e:
                    sink(ProgressMsg.error(str(e)))
    
    # Create global worker instance
    _worker_instance = None
    
    def worker_entry():
        """
        Desktop worker entry point
        
        Returns a worker instance that can be used to send/receive messages
        """
        global _worker_instance
        if _worker_instance is None:
            _worker_instance = DesktopWorker()
            _worker_instance.start()
        return _worker_instance


# ============================================================================
# Multiprocessing Alternative (for CPU-intensive work)
# ============================================================================

class MultiprocessWorker:
    """
    Worker using multiprocessing instead of threading
    
    Better for CPU-bound tasks that need true parallelism
    """
    
    def __init__(self):
        from multiprocessing import Process, Queue
        self.inbox = Queue()
        self.outbox = Queue()
        self.process = None
        self.running = False
    
    def start(self):
        """Start the worker process"""
        from multiprocessing import Process
        
        if self.process and self.process.is_alive():
            return
        
        self.running = True
        self.process = Process(target=self._worker_loop, daemon=True)
        self.process.start()
    
    def stop(self):
        """Stop the worker process"""
        self.running = False
        if self.process:
            self.inbox.put(None)
            self.process.join(timeout=2.0)
            if self.process.is_alive():
                self.process.terminate()
    
    def post_message(self, req: dict):
        """Send a request to the worker (must be picklable)"""
        if not self.running:
            self.start()
        self.inbox.put(req)
    
    def get_message(self, timeout=0.1):
        """Get a progress message from the worker"""
        try:
            return self.outbox.get(timeout=timeout)
        except:
            return None
    
    def _worker_loop(self):
        """Main worker loop (runs in separate process)"""
        while self.running:
            try:
                req_dict = self.inbox.get(timeout=0.1)
                
                if req_dict is None:
                    break
                
                # Deserialize request
                req = WorkerReq.from_dict(req_dict)
                self._handle_request(req)
                
            except Exception as e:
                import traceback
                error_msg = ProgressMsg.error(
                    f"Worker error: {e}\n{traceback.format_exc()}"
                )
                self.outbox.put(error_msg.to_dict())
    
    def _handle_request(self, req: WorkerReq):
        """Handle a worker request"""
        if req.req_type == 'Process':
            source = req.data['source']
            settings = req.data['settings']
            
            def sink(msg: ProgressMsg):
                self.outbox.put(msg.to_dict())
            
            try:
                process_module.process(source, settings, sink) # type: ignore
            except Exception as e:
                import traceback
                sink(ProgressMsg.error(
                    f"Processing error: {e}\n{traceback.format_exc()}"
                ))


# ============================================================================
# Helper for creating workers
# ============================================================================

def create_worker(use_multiprocessing=False):
    """
    Create a worker appropriate for the current environment
    
    Args:
        use_multiprocessing: If True (and not in web), use multiprocessing
                           instead of threading for better CPU parallelism
    
    Returns:
        Worker instance with post_message() and get_message() methods
    """
    if IS_WEB and HAS_PYODIDE:
        # In web environment, just call worker_entry() which sets up handlers
        worker_entry()
        return None  # Worker is implicit in web environment
    elif use_multiprocessing:
        return MultiprocessWorker()
    else:
        return worker_entry()  # Returns DesktopWorker instance


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    # Desktop example
    if not IS_WEB:
        print("Starting worker test...")
        
        # Create worker
        worker = create_worker(use_multiprocessing=False)
        
        # Create a test request
        from ..preset import UnprocessedPreset
        from .util import GenerationSettings
        
        test_source = UnprocessedPreset(
            name="test",
            width=100,
            height=100,
            source_img=[0] * (100 * 100 * 3)
        )
        
        test_settings = GenerationSettings.default("test-id", "test") # type: ignore
        
        req = WorkerReq.process(test_source, test_settings)
        
        # Send request
        worker.post_message(req) # type: ignore
        
        # Receive messages
        import time
        for _ in range(10):
            msg = worker.get_message(timeout=0.5) # type: ignore
            if msg:
                print(f"Received: {msg}")
            time.sleep(0.1)
        
        # Stop worker
        worker.stop() # type: ignore
        print("Worker test complete")