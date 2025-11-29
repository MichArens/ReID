"""
Worker - Background video processing worker
"""
import os
from multiprocessing import Process, Queue
import asyncio
import traceback

from services.db_service import DatabaseService
from services.reid import ReIDService
from enums.video_process_status_enum import VideoProcessStatus


class Worker:
    """Worker process that processes video files from a queue"""
    
    def __init__(self, queue: Queue):
        self.queue = queue
        self.process = None
        
    def start(self):
        self.process = Process(target=self._run)
        self.process.start()
        print(f"Worker process started with PID: {self.process.pid}")
        
    def stop(self):
        if self.process and self.process.is_alive():
            try:
                self.queue.put(None)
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
        asyncio.run(self._async_run())
    
    async def _async_run(self):
        db = DatabaseService()
        await db.connect()
        
        # Initialize ReID service with database connection
        reid_service = ReIDService(db)
        
        print("Worker: Started and waiting for videos...")
        try:
            while True:
                try:
                    item = self.queue.get()
                    
                    if item is None:
                        print("Worker: Received stop signal, shutting down...")
                        break
                    
                    video_id, video_path = item
                    
                    await self._process_video(video_id, video_path, db, reid_service)
                    
                    print(f"Worker: Finished processing {video_path}")
                    
                except KeyboardInterrupt:
                    print("Worker: Received interrupt signal, shutting down...")
                    break
                except Exception as e:
                    print(f"Worker: Error processing video - {e}")
                    traceback.print_exc()
        finally:
            await db.disconnect()
            print("Worker: Cleanup complete, exiting...")
    
    async def _process_video(
        self,
        video_id: str,
        video_path: str,
        db: DatabaseService,
        reid_service: ReIDService
    ):
        """Process a video file and update its status in the database"""
        try:
            # Check if file exists
            if not os.path.exists(video_path):
                print(f"Worker: File not found - {video_path}")
                await db.update_video_status(video_id, VideoProcessStatus.FAILED.value)
                return
            
            # Get file size
            file_size = os.path.getsize(video_path)
            file_size_mb = file_size / (1024 * 1024)
            
            print(f"Worker: Processing video {video_id} - {video_path}")
            print(f"Worker: File size - {file_size} bytes ({file_size_mb:.2f} MB)")
            
            # Process video with ReID and save output video with tracking visualizations
            output_path = await reid_service.process_video(video_path, video_id, save_output_video=True)
            
            # Update database with output path
            if output_path:
                await db.update_video_output_path(video_id, output_path)
                print(f"Worker: Output video saved to {output_path}")
            
            # Mark as completed
            await db.update_video_status(video_id, VideoProcessStatus.COMPLETED.value)
            print(f"Worker: Successfully processed video {video_id}")
            
        except Exception as e:
            print(f"Worker: Error processing video {video_id} - {e}")
            traceback.print_exc()
            # Mark as failed
            try:
                await db.update_video_status(video_id, VideoProcessStatus.FAILED.value)
            except Exception as db_error:
                print(f"Worker: Failed to update video status in database - {db_error}")
                traceback.print_exc()
