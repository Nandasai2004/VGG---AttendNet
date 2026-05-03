"""
Model Retraining Script
=======================
Reloads all face embeddings from dataset using ensemble models (Facenet + VGG-Face)
"""

import os
import time
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from deepface import DeepFace
import pickle

# Configuration
DATASET = "dataset"
MODEL_NAME = "VGG-Face"
MODEL_CACHE_FILE = "dataset/vggface_model_embeddings.pkl"

def is_student_folder(name):
    """Only directories that are student IDs"""
    if not name or name.startswith("."):
        return False
    if name.endswith(".pkl") or "ds_model" in name:
        return False
    return True


def retrain_model():
    """Retrain by reloading all embeddings from dataset"""
    print("=" * 60)
    print(f"MODEL RETRAINING - {MODEL_NAME}")
    print("=" * 60)
    
    # Load model
    print(f"\n1. Loading {MODEL_NAME} model...")
    start = time.time()
    DeepFace.build_model(MODEL_NAME)
    print(f"   Model loaded in {time.time() - start:.2f}s")
    
    # Scan dataset
    print("\n2. Scanning dataset...")
    if not os.path.exists(DATASET):
        print("   ERROR: Dataset folder not found!")
        return
    
    student_folders = []
    for item in os.listdir(DATASET):
        item_path = os.path.join(DATASET, item)
        if os.path.isdir(item_path) and is_student_folder(item):
            student_folders.append(item)
    
    print(f"   Found {len(student_folders)} student folders: {student_folders}")
    
    # Load all embeddings
    print("\n3. Extracting face embeddings...")
    
    embeddings = []
    names = []
    image_paths = []
    
    total_images = 0
    successful = 0
    failed = 0
    
    for student_id in sorted(student_folders):
        student_path = os.path.join(DATASET, student_id)
        images = [f for f in os.listdir(student_path) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        print(f"\n   Processing {student_id}: {len(images)} images")
        
        for img_name in images:
            img_path = os.path.join(student_path, img_name)
            total_images += 1
            
            try:
                emb = DeepFace.represent(
                    img_path=img_path,
                    model_name=MODEL_NAME,
                    enforce_detection=False,
                    align=True
                )[0]["embedding"]
                
                embeddings.append(emb)
                names.append(student_id)
                image_paths.append(img_path)
                successful += 1
                print(f"      ✓ {img_name}")
                
            except Exception as e:
                failed += 1
                print(f"      ✗ {img_name} - {str(e)[:40]}")
    
    # Convert to numpy array
    embeddings = np.array(embeddings)
    
    print("\n" + "=" * 60)
    print("RETRAINING SUMMARY")
    print("=" * 60)
    print(f"Total images processed: {total_images}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {successful/total_images*100:.1f}%")
    print(f"\nTotal embeddings loaded: {len(names)}")
    print(f"Students: {len(set(names))}")
    print(f"Model: {MODEL_NAME}")
    
    # Save to cache
    print("\n4. Saving model cache...")
    cache_data = {
        'embeddings': embeddings,
        'names': names,
        'image_paths': image_paths,
        'model': MODEL_NAME,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(MODEL_CACHE_FILE, 'wb') as f:
        pickle.dump(cache_data, f)
    
    print(f"   Model cache saved: {MODEL_CACHE_FILE}")
    
    # Display statistics per student
    print("\n5. Per-student statistics:")
    from collections import Counter
    student_counts = Counter(names)
    for student, count in sorted(student_counts.items()):
        print(f"   {student}: {count} images")
    
    print("\n" + "=" * 60)
    print("RETRAINING COMPLETE")
    print("=" * 60)
    print("\nThe model is now ready for attendance!")
    print("Run: python face_attendance_run.py")


if __name__ == "__main__":
    retrain_model()
