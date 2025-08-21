import tensorflow as tf
import os
import numpy as np
from PIL import Image
import glob

def parse_tfrecord(tfrecord):
    feature_description = {
        'image/encoded': tf.io.FixedLenFeature([], tf.string),
        'image/object/bbox/xmin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/xmax': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymax': tf.io.VarLenFeature(tf.float32),
        'image/object/class/label': tf.io.VarLenFeature(tf.int64),
        'image/height': tf.io.FixedLenFeature([], tf.int64),
        'image/width': tf.io.FixedLenFeature([], tf.int64),
        'image/filename': tf.io.FixedLenFeature([], tf.string),
    }
    example = tf.io.parse_single_example(tfrecord, feature_description)
    return example

def convert_tfrecords_to_yolo(tfrecord_paths, output_dir, split='train'):
    os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)
    
    raw_dataset = tf.data.TFRecordDataset(tfrecord_paths)
    
    for i, raw_record in enumerate(raw_dataset):
        example = parse_tfrecord(raw_record)
        
        # Get image data
        image = tf.image.decode_image(example['image/encoded']).numpy()
        height = example['image/height'].numpy()
        width = example['image/width'].numpy()
        filename = example['image/filename'].numpy().decode('utf-8')
        
        # Get bounding boxes and labels
        xmins = tf.sparse.to_dense(example['image/object/bbox/xmin']).numpy()
        ymins = tf.sparse.to_dense(example['image/object/bbox/ymin']).numpy()
        xmaxs = tf.sparse.to_dense(example['image/object/bbox/xmax']).numpy()
        ymaxs = tf.sparse.to_dense(example['image/object/bbox/ymax']).numpy()
        labels = tf.sparse.to_dense(example['image/object/class/label']).numpy()
        
        # Prepare YOLO format lines
        yolo_lines = []
        for xmin, ymin, xmax, ymax, label in zip(xmins, ymins, xmaxs, ymaxs, labels):
            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height
            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height
            
            yolo_lines.append(f"{label} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
        
        # Save image
        img = Image.fromarray(image)
        image_path = os.path.join(output_dir, 'images', split, filename)
        img.save(image_path)
        
        # Save labels
        label_path = os.path.join(output_dir, 'labels', split, os.path.splitext(filename)[0] + '.txt')
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_lines))

if __name__ == '__main__':
    # Use glob to collect all tfrecord files
    train_tfrecords = sorted(glob.glob('data/tfrecords/train/*.tfrecord'))
    val_tfrecords = sorted(glob.glob('data/tfrecords/val/*.tfrecord'))

    output_dir = 'data/yolo_dataset'
    
    convert_tfrecords_to_yolo(train_tfrecords, output_dir, split='train')
    convert_tfrecords_to_yolo(val_tfrecords, output_dir, split='val')
