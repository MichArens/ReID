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
            try:
                # Send poison pill to stop the worker
                self.queue.put(None)
                # Wait for graceful shutdown
                self.process.join(timeout=10)
                
                if self.process.is_alive():
                    print("Worker: Graceful shutdown timeout, terminating...")
                    self.process.terminate()
                    self.process.join(timeout=2)
                else:
                    print("Worker process stopped gracefully")
            except Exception as e:
                print(f"Worker: Error during shutdown - {e}")
                if self.process.is_alive():
                    self.process.terminate()
    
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
                
            except KeyboardInterrupt:
                print("Worker: Received interrupt signal, shutting down...")
                break
            except Exception as e:
                print(f"Worker: Error processing video - {e}")
                try:
                    # Still acknowledge even on error to prevent blocking
                    self.queue.task_done()
                except:
                    pass  # Queue might be closed
        
        print("Worker: Cleanup complete, exiting...")
    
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

