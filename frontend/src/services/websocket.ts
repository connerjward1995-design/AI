"""WebSocket service for real-time chat."""

import asyncio
from typing import Callable

class WebSocketService:
    """Client-side WebSocket service."""
    
    def __init__(self):
        self.ws = None
        self.connected = False
    
    def connect(self, url: str, on_message: Callable):
        """Connect to WebSocket."""
        # This would be implemented on the client side with browser WebSocket API
        pass
    
    def send(self, message: dict):
        """Send message through WebSocket."""
        pass
    
    def disconnect(self):
        """Disconnect WebSocket."""
        pass
