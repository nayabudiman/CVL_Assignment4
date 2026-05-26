import os
import requests
import sys

DEFAULT_VIDEO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi"

def download_sample_video(url=DEFAULT_VIDEO_URL, output_dir="data", filename="vtest.avi"):

    os.makedirs(output_dir, exist_ok=True)
    destination_path = os.path.abspath(os.path.join(output_dir, filename))
        
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        chunk_size = 1024 * 64  
        
        with open(destination_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    file.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        sys.stdout.write(f"\r[INFO] Progress: {percent:.1f}% ({downloaded / (1024*1024):.2f} MB / {total_size / (1024*1024):.2f} MB)")
                        sys.stdout.flush()
        print("\nDownload completed successfully.")
        return destination_path
        
    except requests.exceptions.RequestException as e:
        print(f"\nFailed to download video: {e}")
        if os.path.exists(destination_path):
            os.remove(destination_path)
        raise e

if __name__ == "__main__":
    try:
        path = download_sample_video()
        print(f"Downloaded test video path: {path}")
    except Exception as e:
        print(f"Failed to run loader test: {e}")
        sys.exit(1)
