"""
API Test Script for Mini Re-ID Service

This script tests the API endpoints by:
1. Uploading a video
2. Polling status until completed/failed
3. Fetching persons and their anomalies
"""

import requests
import time
import sys
import argparse

BASE_URL = "http://localhost:8001"


def test_health():
    """Test the health check endpoint"""
    print("\n" + "="*50)
    print("Testing Health Endpoint")
    print("="*50)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    
    if response.status_code == 200:
        print("✓ Health check passed!")
        return True
    else:
        print("✗ Health check failed!")
        return False


def upload_video(video_path: str) -> str | None:
    """Upload a video and return the video_id"""
    print("\n" + "="*50)
    print(f"Uploading Video: {video_path}")
    print("="*50)
    
    try:
        with open(video_path, "rb") as f:
            files = {"file": (video_path, f, "video/mp4")}
            response = requests.post(f"{BASE_URL}/videos", files=files)
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        
        if response.status_code == 202:
            video_id = response.json().get("video_id")
            print(f"✓ Video uploaded successfully! ID: {video_id}")
            return video_id
        else:
            print("✗ Video upload failed!")
            return None
    except FileNotFoundError:
        print(f"✗ Error: Video file not found at {video_path}")
        return None
    except Exception as e:
        print(f"✗ Error uploading video: {e}")
        return None


def poll_video_status(video_id: str, poll_interval: int = 5, max_attempts: int = 60) -> str | None:
    """Poll video status until completed or failed"""
    print("\n" + "="*50)
    print(f"Polling Video Status (every {poll_interval}s)")
    print("="*50)
    
    attempts = 0
    while attempts < max_attempts:
        attempts += 1
        
        response = requests.get(f"{BASE_URL}/videos/{video_id}/status")
        
        if response.status_code != 200:
            print(f"✗ Error getting status: {response.status_code}")
            return None
        
        data = response.json()
        status = data.get("status")
        
        print(f"[Attempt {attempts}] Status: {status}")
        
        if status == "completed":
            print("✓ Video processing completed!")
            return status
        elif status == "failed":
            print("✗ Video processing failed!")
            return status
        
        # Wait before next poll
        time.sleep(poll_interval)
    
    print(f"✗ Timeout: Max attempts ({max_attempts}) reached")
    return None


def get_persons():
    """Fetch all persons with their appearances"""
    print("\n" + "="*50)
    print("Fetching Persons")
    print("="*50)
    
    response = requests.get(f"{BASE_URL}/persons")
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        persons = response.json()
        print(f"✓ Found {len(persons)} person(s)")
        
        for person in persons:
            person_id = person.get("person_id")
            appearances = person.get("appearances", [])
            print(f"\n  Person ID: {person_id}")
            print(f"  Appearances: {len(appearances)}")
            
            for i, appearance in enumerate(appearances[:5]):  # Show first 5
                print(f"    [{i+1}] Video: {appearance.get('video_id')}, "
                      f"Start: {appearance.get('start_ts')}, End: {appearance.get('end_ts')}")
            
            if len(appearances) > 5:
                print(f"    ... and {len(appearances) - 5} more appearances")
        
        return persons
    else:
        print(f"✗ Error fetching persons: {response.json()}")
        return []


def get_person_anomalies(person_id: str):
    """Fetch anomalies for a specific person"""
    print("\n" + "-"*40)
    print(f"Fetching Anomalies for Person: {person_id[:8]}...")
    print("-"*40)
    
    response = requests.get(f"{BASE_URL}/persons/{person_id}/anomalies")
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        anomalies = response.json()
        print(f"✓ Found {len(anomalies)} anomaly/anomalies")
        
        for i, anomaly in enumerate(anomalies):
            print(f"  [{i+1}] Video: {anomaly.get('video_id')}, "
                  f"Timestamp: {anomaly.get('timestamp')}, "
                  f"Type: {anomaly.get('type')}")
        
        return anomalies
    elif response.status_code == 404:
        print("✗ Person not found")
        return []
    else:
        print(f"✗ Error fetching anomalies: {response.json()}")
        return []


def run_full_test(video_path: str, poll_interval: int = 5):
    """Run the complete test flow"""
    print("\n" + "#"*60)
    print("#" + " "*20 + "API TEST START" + " "*22 + "#")
    print("#"*60)
    
    # 1. Health check
    if not test_health():
        print("\n❌ Server not healthy. Aborting tests.")
        return False
    
    # 2. Upload video
    video_id = upload_video(video_path)
    if not video_id:
        print("\n❌ Failed to upload video. Aborting tests.")
        return False
    
    # 3. Poll status
    status = poll_video_status(video_id, poll_interval=poll_interval)
    if status != "completed":
        print(f"\n❌ Video processing did not complete successfully. Status: {status}")
        return False
    
    # 4. Get persons
    persons = get_persons()
    
    # 5. Get anomalies for each person
    if persons:
        print("\n" + "="*50)
        print("Fetching Anomalies for All Persons")
        print("="*50)
        
        for person in persons:
            person_id = person.get("person_id")
            get_person_anomalies(person_id)
    
    print("\n" + "#"*60)
    print("#" + " "*20 + "API TEST END" + " "*24 + "#")
    print("#"*60)
    print("\n✅ All tests completed successfully!")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Test the Mini Re-ID Service API")
    parser.add_argument(
        "video_path",
        nargs="?",
        default="video.mp4",
        help="Path to the video file to upload (default: video.mp4)"
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=5,
        help="Seconds between status polls (default: 5)"
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8001",
        help="Base URL of the API (default: http://localhost:8001)"
    )
    parser.add_argument(
        "--health-only",
        action="store_true",
        help="Only run health check"
    )
    parser.add_argument(
        "--persons-only",
        action="store_true",
        help="Only fetch persons and anomalies (skip video upload)"
    )
    
    args = parser.parse_args()
    
    global BASE_URL
    BASE_URL = args.base_url
    
    print(f"API Base URL: {BASE_URL}")
    
    if args.health_only:
        test_health()
    elif args.persons_only:
        if test_health():
            persons = get_persons()
            for person in persons:
                get_person_anomalies(person.get("person_id"))
    else:
        run_full_test(args.video_path, poll_interval=args.poll_interval)


if __name__ == "__main__":
    main()

