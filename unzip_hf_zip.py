import os
import zipfile
from tqdm import tqdm
from huggingface_hub import snapshot_download

def modelscope_flag_set():
    """Check if modelscope should be used"""
    try:
        from modelscope import dataset_snapshot_download
        return True
    except ImportError:
        return False

def get_chunk_number(filename):
    try:
        num = filename.split("chunk_")[1].split(".zip")[0]
        return int(num)
    except:
        return float('inf')

def extract_zip_chunks(zip_files, target_dir, desc):
    os.makedirs(target_dir, exist_ok=True)
    for zip_path in tqdm(zip_files, desc=desc):
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(target_dir)
        except Exception as e:
            print(f"Error extracting {zip_path}: {e}")

def unzip_hf_zip(pth):

    download_dir = pth
    target_dir = "."
    videos_dir = os.path.join(target_dir, "cg_videos_720p")
    clue_videos_dir = os.path.join(target_dir, "cg_clue_videos")
    subtitles_dir = os.path.join(target_dir, "cg_subtitles")

    if os.path.exists(videos_dir) and os.path.exists(subtitles_dir) \
            and os.path.exists(clue_videos_dir):
        print("all exists")
        return

    video_zip_files = [
        os.path.join(download_dir, file) for file in os.listdir(download_dir)
        if file.endswith('.zip') and file.startswith('video_chunk_')
    ]

    video_zip_files = sorted(video_zip_files, key=lambda x: get_chunk_number(os.path.basename(x)))

    if video_zip_files:
        print("Extracting video files...")
        extract_zip_chunks(video_zip_files, videos_dir, "Extracting videos")
        print(f"Successfully extracted to {videos_dir}")
    else:
        print("No video_chunk_*.zip files found")

    clue_video_zip_files = [
        os.path.join(download_dir, file) for file in os.listdir(download_dir)
        if file.endswith('.zip') and file.startswith('clue_video_chunk_')
    ]

    clue_video_zip_files = sorted(clue_video_zip_files, key=lambda x: get_chunk_number(os.path.basename(x)))

    if clue_video_zip_files:
        print("Extracting clue video files...")
        extract_zip_chunks(clue_video_zip_files, clue_videos_dir, "Extracting clue videos")
        print(f"Successfully extracted to {clue_videos_dir}")
    else:
        print("No clue_video_chunk_*.zip files found")

    print("Extracting subtitle files ...")

    subtitles_zip = os.path.join(download_dir, "subtitles.zip")

    if os.path.exists(subtitles_zip):
        try:
            with zipfile.ZipFile(subtitles_zip, 'r') as zip_ref:
                total_files = len(zip_ref.namelist())

                for file in tqdm(zip_ref.namelist(), desc="Extracting", total=total_files):
                    zip_ref.extract(file, target_dir)

            print(f"Successfully extracted to {target_dir}")
        except Exception as e:
            print(f"Error during extraction: {e}")
    else:
        print("subtitles.zip not found")

if __name__ == "__main__":
    repo_id = "CG-Bench/CG-Bench"

    if modelscope_flag_set():
        from modelscope import dataset_snapshot_download
        dataset_path = dataset_snapshot_download(dataset_id=repo_id)
    else:
        dataset_path = snapshot_download(repo_id=repo_id, repo_type='dataset', local_dir="./cg_bench")

    unzip_hf_zip(dataset_path)
