import os
import json
import shutil
import random
from PIL import Image


class_mapping = {'circle': 0, 'rectangle': 1} 
raw_images_dir = 'data/raw_images'             
output_dir = 'data/yolo_dataset'             
annotations_path = 'data/raw_annotations/annotation.json'  
val_split = 0.2  

for folder in ['images/train', 'images/val', 'labels/train', 'labels/val']:
    os.makedirs(f'{output_dir}/{folder}', exist_ok=True)


with open(annotations_path) as f:
    annotations = json.load(f)


image_names = list(annotations.keys())
random.shuffle(image_names)
split_idx = int(len(image_names) * (1 - val_split))
train_images = image_names[:split_idx]
val_images = image_names[split_idx:]


def convert_bbox(size, box):
    """Convert [x_min, y_min, x_max, y_max] to YOLO format."""
    width, height = size
    x_center = (box[0] + box[2]) / 2.0 / width
    y_center = (box[1] + box[3]) / 2.0 / height
    w = (box[2] - box[0]) / width
    h = (box[3] - box[1]) / height
    return (x_center, y_center, w, h)


def process_images(image_list, dataset_type='train'):
    for image_name in image_list:
        objects = annotations[image_name]
        
       
        src_image = f'{raw_images_dir}/{image_name}'
        dst_image = f'{output_dir}/images/{dataset_type}/{image_name}'
        
        if os.path.exists(src_image):
            shutil.copy2(src_image, dst_image) 
        else:
            print(f"Warning: {src_image} not found. Skipping.")
            continue

       
        with Image.open(src_image) as img:
            width, height = img.size

       
        yolo_lines = []
        for obj in objects:
            class_id = class_mapping[obj['category']]
            x_center, y_center, w, h = convert_bbox((width, height), obj['box'])
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

      
        label_name = os.path.splitext(image_name)[0] + '.txt'
        label_path = f'{output_dir}/labels/{dataset_type}/{label_name}'
        
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_lines))


process_images(train_images, 'train')
process_images(val_images, 'val')

print(f"Conversion complete! Split: {len(train_images)} train, {len(val_images)} val images")