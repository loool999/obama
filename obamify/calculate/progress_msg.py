"""
obamify/app/calculate/progress_msg.py - Progress message types
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List
from enum import Enum
import json


class ProgressMsgType(Enum):
    """Progress message types"""
    STARTED = "Started"
    PROGRESS = "Progress"
    COMPLETE = "Complete"
    ERROR = "Error"
    STATUS = "Status"
    PREVIEW = "Preview"
    CANCELLED = "Cancelled"


@dataclass
class ProgressMsg:
    """
    Progress message for worker communication
    
    Equivalent to Rust's ProgressMsg enum
    """
    msg_type: ProgressMsgType
    data: Dict[str, Any]
    
    # ========================================================================
    # Constructors for each message type
    # ========================================================================
    
    @staticmethod
    def started(message: str = "Processing started") -> 'ProgressMsg':
        """Create a 'Started' message"""
        return ProgressMsg(
            msg_type=ProgressMsgType.STARTED,
            data={'message': message}
        )
    
    @staticmethod
    def progress(
        current: int,
        total: int,
        message: Optional[str] = None
    ) -> 'ProgressMsg':
        """
        Create a 'Progress' message
        
        Args:
            current: Current progress value
            total: Total progress value
            message: Optional status message
        """
        percentage = (current / total * 100.0) if total > 0 else 0.0
        return ProgressMsg(
            msg_type=ProgressMsgType.PROGRESS,
            data={
                'current': current,
                'total': total,
                'percentage': percentage,
                'message': message or f"{current}/{total}"
            }
        )
    
    @staticmethod
    def complete(
        result: Optional[Any] = None,
        message: str = "Processing complete"
    ) -> 'ProgressMsg':
        """
        Create a 'Complete' message
        
        Args:
            result: Optional result data (e.g., assignments, image data)
            message: Completion message
        """
        return ProgressMsg(
            msg_type=ProgressMsgType.COMPLETE,
            data={
                'message': message,
                'result': result
            }
        )
    
    @staticmethod
    def error(error_message: str) -> 'ProgressMsg':
        """
        Create an 'Error' message
        
        Args:
            error_message: Error description
        """
        return ProgressMsg(
            msg_type=ProgressMsgType.ERROR,
            data={'error': error_message}
        )
    
    @staticmethod
    def status(message: str, details: Optional[Dict] = None) -> 'ProgressMsg':
        """
        Create a 'Status' message
        
        Args:
            message: Status message
            details: Optional additional details
        """
        data = {'message': message}
        if details:
            data.update(details)
        return ProgressMsg(
            msg_type=ProgressMsgType.STATUS,
            data=data
        )
    
    @staticmethod
    def preview(
        image_data: Optional[List[int]] = None,
        assignments: Optional[List[int]] = None,
        width: Optional[int] = None,
        height: Optional[int] = None
    ) -> 'ProgressMsg':
        """
        Create a 'Preview' message with image data
        
        Args:
            image_data: RGB image data as list of bytes
            assignments: Pixel assignments
            width: Image width
            height: Image height
        """
        return ProgressMsg(
            msg_type=ProgressMsgType.PREVIEW,
            data={
                'image_data': image_data,
                'assignments': assignments,
                'width': width,
                'height': height
            }
        )
    
    @staticmethod
    def cancelled(message: str = "Processing cancelled") -> 'ProgressMsg':
        """Create a 'Cancelled' message"""
        return ProgressMsg(
            msg_type=ProgressMsgType.CANCELLED,
            data={'message': message}
        )
    
    # ========================================================================
    # Query methods
    # ========================================================================
    
    def is_started(self) -> bool:
        """Check if this is a Started message"""
        return self.msg_type == ProgressMsgType.STARTED
    
    def is_progress(self) -> bool:
        """Check if this is a Progress message"""
        return self.msg_type == ProgressMsgType.PROGRESS
    
    def is_complete(self) -> bool:
        """Check if this is a Complete message"""
        return self.msg_type == ProgressMsgType.COMPLETE
    
    def is_error(self) -> bool:
        """Check if this is an Error message"""
        return self.msg_type == ProgressMsgType.ERROR
    
    def is_status(self) -> bool:
        """Check if this is a Status message"""
        return self.msg_type == ProgressMsgType.STATUS
    
    def is_preview(self) -> bool:
        """Check if this is a Preview message"""
        return self.msg_type == ProgressMsgType.PREVIEW
    
    def is_cancelled(self) -> bool:
        """Check if this is a Cancelled message"""
        return self.msg_type == ProgressMsgType.CANCELLED
    
    def is_terminal(self) -> bool:
        """Check if this is a terminal message (Complete, Error, or Cancelled)"""
        return self.msg_type in (
            ProgressMsgType.COMPLETE,
            ProgressMsgType.ERROR,
            ProgressMsgType.CANCELLED
        )
    
    # ========================================================================
    # Data accessors
    # ========================================================================
    
    def get_message(self) -> Optional[str]:
        """Get the message text if available"""
        return self.data.get('message')
    
    def get_error(self) -> Optional[str]:
        """Get error message if this is an Error"""
        if self.is_error():
            return self.data.get('error')
        return None
    
    def get_percentage(self) -> Optional[float]:
        """Get progress percentage if this is a Progress message"""
        if self.is_progress():
            return self.data.get('percentage')
        return None
    
    def get_result(self) -> Optional[Any]:
        """Get result data if this is a Complete message"""
        if self.is_complete():
            return self.data.get('result')
        return None
    
    def get_current_total(self) -> Optional[tuple]:
        """Get (current, total) if this is a Progress message"""
        if self.is_progress():
            return (self.data.get('current'), self.data.get('total'))
        return None
    
    # ========================================================================
    # Serialization
    # ========================================================================
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize to dictionary
        
        Returns:
            Dictionary representation
        """
        return {
            'type': self.msg_type.value,
            'data': self.data
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> 'ProgressMsg':
        """
        Deserialize from dictionary
        
        Args:
            data: Dictionary representation
        
        Returns:
            ProgressMsg instance
        """
        msg_type_str = data.get('type', 'Status')
        
        # Find matching enum value
        msg_type = None
        for t in ProgressMsgType:
            if t.value == msg_type_str:
                msg_type = t
                break
        
        if msg_type is None:
            # Default to Status for unknown types
            msg_type = ProgressMsgType.STATUS
        
        return ProgressMsg(
            msg_type=msg_type,
            data=data.get('data', {})
        )
    
    def to_json(self) -> str:
        """Serialize to JSON string"""
        return json.dumps(self.to_dict())
    
    @staticmethod
    def from_json(json_str: str) -> 'ProgressMsg':
        """Deserialize from JSON string"""
        return ProgressMsg.from_dict(json.loads(json_str))
    
    # ========================================================================
    # Display
    # ========================================================================
    
    def __str__(self) -> str:
        """String representation"""
        if self.is_error():
            return f"Error: {self.get_error()}"
        elif self.is_progress():
            current, total = self.get_current_total()
            pct = self.get_percentage()
            return f"Progress: {current}/{total} ({pct:.1f}%)"
        elif self.is_complete():
            return f"Complete: {self.get_message()}"
        elif self.is_started():
            return f"Started: {self.get_message()}"
        elif self.is_cancelled():
            return f"Cancelled: {self.get_message()}"
        else:
            return f"{self.msg_type.value}: {self.get_message()}"
    
    def __repr__(self) -> str:
        """Developer representation"""
        return f"ProgressMsg(type={self.msg_type.value}, data={self.data})"


# ============================================================================
# Alternative: Simple enum-like class (closer to Rust enum)
# ============================================================================

class ProgressMsgSimple:
    """
    Simpler alternative that's closer to Rust's enum syntax
    
    Usage:
        msg = ProgressMsgSimple.Error("Something went wrong")
        msg = ProgressMsgSimple.Progress(50, 100)
        msg = ProgressMsgSimple.Complete(assignments)
    """
    
    def __init__(self, variant: str, *args, **kwargs):
        self.variant = variant
        self.args = args
        self.kwargs = kwargs
    
    @classmethod
    def Started(cls, message="Processing started"):
        return cls("Started", message=message)
    
    @classmethod
    def Progress(cls, current: int, total: int, message=None):
        return cls("Progress", current=current, total=total, message=message)
    
    @classmethod
    def Complete(cls, result=None):
        return cls("Complete", result=result)
    
    @classmethod
    def Error(cls, error: str):
        return cls("Error", error=error)
    
    @classmethod
    def Status(cls, message: str):
        return cls("Status", message=message)
    
    @classmethod
    def Preview(cls, image_data=None, assignments=None):
        return cls("Preview", image_data=image_data, assignments=assignments)
    
    @classmethod
    def Cancelled(cls):
        return cls("Cancelled")
    
    def to_dict(self):
        return {
            'variant': self.variant,
            **self.kwargs
        }
    
    @classmethod
    def from_dict(cls, data):
        variant = data.pop('variant', 'Status')
        return cls(variant, **data)
    
    def __str__(self):
        return f"{self.variant}({self.kwargs})"


# ============================================================================
# Example usage
# ============================================================================

if __name__ == "__main__":
    # Create various message types
    msg1 = ProgressMsg.started()
    print(msg1)
    
    msg2 = ProgressMsg.progress(50, 100, "Processing pixels")
    print(msg2)
    print(f"Percentage: {msg2.get_percentage()}%")
    
    msg3 = ProgressMsg.complete(result=[1, 2, 3, 4], message="All done!")
    print(msg3)
    print(f"Result: {msg3.get_result()}")
    
    msg4 = ProgressMsg.error("Something went wrong!")
    print(msg4)
    print(f"Is error? {msg4.is_error()}")
    print(f"Error text: {msg4.get_error()}")
    
    msg5 = ProgressMsg.preview(
        image_data=[255, 0, 0] * 100,
        assignments=list(range(100)),
        width=10,
        height=10
    )
    print(msg5)
    
    # Test serialization
    json_str = msg2.to_json()
    print(f"\nSerialized: {json_str}")
    
    msg2_restored = ProgressMsg.from_json(json_str)
    print(f"Restored: {msg2_restored}")
    
    # Test terminal check
    print(f"\nmsg2 is terminal? {msg2.is_terminal()}")
    print(f"msg3 is terminal? {msg3.is_terminal()}")
    print(f"msg4 is terminal? {msg4.is_terminal()}")
    
    print("\nAll tests passed!")