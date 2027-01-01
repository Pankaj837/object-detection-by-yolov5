# Week 3 — Training YOLOv5 on the MOT17 Dataset

## Overview
Week 3 focused on the practical implementation of training YOLOv5 models on a real-world dataset. The MOT17 dataset was used to train a pedestrian detection model, with emphasis on understanding the dataset structure, preprocessing requirements, and the training workflow. This week connected object detection theory with hands-on model training and evaluation.

## Topics Covered

### MOT17 Dataset Understanding
- MOT17 is a benchmark dataset designed for pedestrian detection and multi-object tracking.
- The dataset contains real-world video sequences with challenges such as crowd density, occlusions, camera motion, and varying lighting conditions.
- Each video sequence appears in multiple versions due to different precomputed detectors, while sharing the same ground truth annotations and image frames.
- Only one version per sequence was selected to avoid data duplication during training.

### Data Preprocessing
- Conversion of MOT17 ground truth annotations to YOLO format.
- Transformation of bounding boxes from top-left coordinate format to normalized center-based format.
- Organization of the converted images and labels into YOLO's `images/` and `labels/` folders (all frames used for
  training; no separate validation split was made, so validation metrics were computed on the training images).
- Creation of a `data.yaml` file specifying dataset paths, number of classes, and class names.

### YOLOv5 Model Training
- Training multiple YOLOv5 variants for pedestrian detection (10 epochs, 640 px, batch 16).
- Runs recorded in the notebook (metrics on the training images):
  - YOLOv5s, all layers: mAP@0.5 0.904, mAP@0.5:0.95 0.620
  - YOLOv5m, all layers (stopped during the last epoch): mAP@0.5 0.927, mAP@0.5:0.95 0.677 after 9 epochs
  - First 15 layers frozen: mAP@0.5 0.818, mAP@0.5:0.95 0.487 (the log reports a YOLOv5s-sized model, although the
    cell names yolov5m)
- Use of transfer learning to leverage pre-trained weights.
- Comparison of training behavior across different model configurations.

### Model Comparison and Analysis
- All scores here are on the training images, so they show how well each model fits them, not which is best on new videos.
- Evaluation of detection quality across different YOLOv5 models.
- Freezing layers cut training GPU memory from about 3.9 GB to 1.9 GB but not training time (1.16 h against
  1.13 h for 10 epochs), and lowered mAP@0.5:0.95 from 0.620 to 0.487; the larger YOLOv5m scored highest but used about 6.9 GB.
- Analysis of trade-offs between detection accuracy and computational efficiency.



## Key Learnings
- Dataset understanding and preprocessing are critical for successful model training.
- YOLOv5 can be effectively trained for pedestrian detection using MOT17.
- Freezing early layers retains general visual features and saves memory, but in these 10-epoch runs it also lowered the fit to the training images. Whether it helps or hurts on new videos was not tested.
- Model selection depends on the balance between accuracy and inference efficiency.

## Conclusion & Next Steps
Week 3 successfully demonstrated the complete workflow of training YOLOv5 models on a real-world dataset. The trained pedestrian detector serves as the foundation for object tracking and behavior analysis.

In the next week, the focus will shift to object tracking and object detection using the trained YOLOv5 models.
