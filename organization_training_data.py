import os
import tqdm
import shutil
import random
from math import ceil

def organization_images():
    # Define paths
    source_path = "incremental_training"
    base_output_path = "training_data"
    pytorch_path = os.path.join(base_output_path, "pytorch")

    # Define subfolders
    subfolders = ["train", "val", "gallery", "query"]

    # Create necessary directories
    for subfolder in subfolders:
        os.makedirs(os.path.join(pytorch_path, subfolder), exist_ok=True)

    # Collect all images per label
    label_images = {}

    for label in os.listdir(source_path):
        label_path = os.path.join(source_path, label)
        
        if not os.path.isdir(label_path):
            continue  # Skip non-folder files
        
        images = sorted([img for img in os.listdir(label_path) if img.lower().endswith(".jpg")])
        if images:
            label_images[label] = images

    # Determine number of query images per label
    total_images = sum(len(imgs) for imgs in label_images.values())
    query_size = int(total_images * 0.2)  # 20% of all images
    query_per_label = {label: ceil(query_size / len(label_images)) for label in label_images}

    # Assign images to datasets
    for label, images in tqdm.tqdm(label_images.items()):
        random.shuffle(images)  # Shuffle for fair query distribution

        query_count = min(query_per_label[label], len(images))  # Ensure it doesn't exceed available images
        query_images = images[:query_count]
        remaining_images = images[query_count:]

        # First image of remaining goes to val
        val_images = remaining_images[:1]
        train_images = remaining_images[1:]

        for img in images:
            # image_id = f"{label}_{img}"
            image_id = img
            src_path = os.path.join(source_path, label, img)

            # Assign to gallery (all images)
            dst_folder = os.path.join(pytorch_path, "gallery", label)
            os.makedirs(dst_folder, exist_ok=True)
            shutil.copy(src_path, os.path.join(dst_folder, image_id))

            # Assign to query (selected images)
            if img in query_images:
                dst_folder = os.path.join(pytorch_path, "query", label)
                os.makedirs(dst_folder, exist_ok=True)
                shutil.copy(src_path, os.path.join(dst_folder, image_id))

            # Assign to val (first remaining image)
            elif img in val_images:
                dst_folder = os.path.join(pytorch_path, "val", label)
                os.makedirs(dst_folder, exist_ok=True)
                shutil.copy(src_path, os.path.join(dst_folder, image_id))

            # Assign to train (remaining images)
            else:
                dst_folder = os.path.join(pytorch_path, "train", label)
                os.makedirs(dst_folder, exist_ok=True)
                shutil.copy(src_path, os.path.join(dst_folder, image_id))

    print("Reorganization complete!")


def organization_images_v2():
    # Define paths
    source_path = "incremental_training"
    base_output_path = "training_data"
    pytorch_path = os.path.join(base_output_path, "pytorch")

    # Define subfolders
    subfolders = ["train", "val"]

    # Create necessary directories
    for subfolder in subfolders:
        os.makedirs(os.path.join(pytorch_path, subfolder), exist_ok=True)

    # Collect all images per label
    label_images = {}

    for label in os.listdir(source_path):
        label_path = os.path.join(source_path, label)
        
        if not os.path.isdir(label_path):
            continue  # Skip non-folder files
        
        images = sorted([img for img in os.listdir(label_path) if img.lower().endswith(".jpg")])
        if images:
            label_images[label] = images

    # Assign images to datasets
    for label, images in tqdm.tqdm(label_images.items()):
        random.shuffle(images)  # Shuffle for fair query distribution

        if len(images) > 2:
            # First image of remaining goes to val
            val_images = images[:1]
            train_images = images[1:]
        else:
            val_images = []
            train_images = images

        for img in images:
            # image_id = f"{label}_{img}"
            image_id = img
            src_path = os.path.join(source_path, label, img)

            # Assign to val (first remaining image)
            if img in val_images:
                dst_folder = os.path.join(pytorch_path, "val", label)
                os.makedirs(dst_folder, exist_ok=True)
                shutil.copy(src_path, os.path.join(dst_folder, image_id))

            # Assign to train (remaining images)
            else:
                dst_folder = os.path.join(pytorch_path, "train", label)
                os.makedirs(dst_folder, exist_ok=True)
                shutil.copy(src_path, os.path.join(dst_folder, image_id))

    print("Reorganization complete!")
