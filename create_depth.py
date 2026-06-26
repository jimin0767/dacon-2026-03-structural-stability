import os
import torch
from PIL import Image
from transformers import pipeline
from tqdm.auto import tqdm

# 1. Device and Pipeline Setup
device = 0 if torch.cuda.is_available() else -1
print("Loading model... (Downloading might take a while on first run)")

# Load Depth Anything V2 Small model (Lightweight and fast)
pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=device)

# 2. Target Folders
folders = ['./open/train', './open/dev', './open/test']

print("\n=== Starting Depth Map Extraction ===")
for folder_path in folders:
    if not os.path.exists(folder_path): 
        continue
    
    sample_ids = os.listdir(folder_path)
    # Filter out non-directories (like CSV files)
    sample_ids = [d for d in sample_ids if os.path.isdir(os.path.join(folder_path, d))]
    
    for sample_id in tqdm(sample_ids, desc=f"Processing {folder_path}"):
        sample_dir = os.path.join(folder_path, sample_id)
        
        for view in ['front', 'top']:
            img_path = os.path.join(sample_dir, f'{view}.png')
            depth_path = os.path.join(sample_dir, f'{view}_depth.png')
            
            # Skip if depth map already exists or original image is missing
            if os.path.exists(depth_path) or not os.path.exists(img_path): 
                continue
            
            # Load original RGB image and infer depth
            image = Image.open(img_path).convert('RGB')
            depth_output = pipe(image)
            
            # Save depth image (Grayscale 'L' mode)
            depth_output["depth"].save(depth_path)

print("=== Depth Map Extraction Completed! ===")