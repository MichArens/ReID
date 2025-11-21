import os
from multiprocessing import Process, JoinableQueue
import time


class Worker:
    """Worker process that processes video files from a queue"""
    
    def __init__(self, queue: JoinableQueue):
        self.queue = queue
        self.process = None
        
    def start(self):
        """Start the worker process"""
        self.process = Process(target=self._run)
        self.process.start()
        print(f"Worker process started with PID: {self.process.pid}")
        
    def stop(self):
        """Stop the worker process"""
        if self.process and self.process.is_alive():
            self.queue.put(None)
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
            print("Worker process stopped")
    
    def _run(self):
        """Main worker loop that processes items from the queue"""
        print("Worker: Started and waiting for video paths...")
        
        while True:
            try:
                # Wait for a video path from the queue
                video_path = self.queue.get()
                
                # Check for poison pill (None signals to stop)
                if video_path is None:
                    self.queue.task_done()  # Acknowledge the stop signal
                    print("Worker: Received stop signal, shutting down...")
                    break
                
                # Process the video
                self._process_video(video_path)
                
                # Acknowledge that the task is complete
                self.queue.task_done()
                print(f"Worker: Finished processing {video_path}")
                
            except Exception as e:
                print(f"Worker: Error processing video - {e}")
                # Still acknowledge even on error to prevent blocking
                self.queue.task_done()
    
    def _process_video(self, video_path: str):
        """Process a video file"""
        try:
            # Check if file exists
            if not os.path.exists(video_path):
                print(f"Worker: File not found - {video_path}")
                return
            
            # Get file size
            file_size = os.path.getsize(video_path)
            
            # Convert to human-readable format
            file_size_mb = file_size / (1024 * 1024)
            
            print(f"Worker: Processing video - {video_path}")
            print(f"Worker: File size - {file_size} bytes ({file_size_mb:.2f} MB)")
            
        except Exception as e:
            print(f"Worker: Error getting file size for {video_path} - {e}")

