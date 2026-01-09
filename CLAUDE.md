# CLAUDE.md - AI Assistant Guide for Face Recognition Project

## Project Overview

This is a real-time face recognition system built with Python, TensorFlow, and OpenCV. The project implements FaceNet-based face recognition using MTCNN for face detection and SVM for classification. Originally created by Bahattin Urgancı (2018), this system can identify faces in real-time from webcam or video files.

**Key Technologies:**
- TensorFlow 1.x (legacy version)
- OpenCV for computer vision
- FaceNet for face embeddings
- MTCNN for face detection
- SVM (Support Vector Machine) for classification
- Python 3.6+ (Anaconda environment recommended)

**License:** MIT License (Copyright 2018 Bahattin Urgancı)

---

## Repository Structure

```
face-recognition/
├── Core Python Scripts
│   ├── detect_face.py                    # MTCNN face detection implementation
│   ├── facenet.py                        # FaceNet network and utilities
│   ├── capture-images.py                 # Capture training images from webcam
│   ├── aligndata_first.py                # Align and preprocess face images
│   ├── create_classifier_se.py           # Train SVM classifier
│   ├── detect_facese_real_time.py        # Real-time recognition (webcam)
│   └── detect_facese_real_time_with_incFrame.py  # Recognition from video file
│
├── Data Directories (created by setup script)
│   ├── input_dir/                        # Raw training images (organized by person name)
│   ├── out_dir/                          # Aligned/preprocessed face images
│   ├── my_class/                         # Trained classifier models (.pkl files)
│   ├── pre_model/                        # Pre-trained FaceNet model
│   │   └── 20180408-102900/              # CASIA-WebFace trained model
│   │       └── 20180408-102900.pb        # TensorFlow frozen graph
│   └── d_npy/                            # MTCNN network weights
│       ├── det1.npy                      # P-Net weights
│       ├── det2.npy                      # R-Net weights
│       └── det3.npy                      # O-Net weights
│
├── Support Files
│   ├── haarcascade_data/                 # Haar cascade classifiers
│   │   ├── haarcascade_frontalface_alt.xml
│   │   └── lbpcascade_frontalface.xml
│   ├── create_dir_setup.sh               # Setup script for directory structure
│   ├── .gitignore                        # Git ignore patterns
│   ├── LICENSE                           # MIT License
│   └── README.md                         # Basic project description (Turkish)
│
└── Configuration
    └── .vscode/
        ├── settings.json                 # Python path configuration
        └── launch.json                   # Debug configurations
```

---

## System Architecture

### 1. Face Detection Pipeline (MTCNN)
The system uses Multi-task Cascaded Convolutional Networks (MTCNN) for robust face detection:

- **P-Net (Proposal Network)**: Fast proposal generation
- **R-Net (Refine Network)**: Refinement of proposals
- **O-Net (Output Network)**: Final bounding boxes and facial landmarks

**Implementation:** `detect_face.py`
**Model Weights:** `d_npy/det1.npy`, `d_npy/det2.npy`, `d_npy/det3.npy`

### 2. Face Recognition Pipeline (FaceNet)
Uses FaceNet architecture to generate 128-dimensional face embeddings:

- **Pre-trained Model**: CASIA-WebFace dataset (10,575 identities, 494,414 images)
- **Model Location**: `pre_model/20180408-102900/20180408-102900.pb`
- **Download Link**: [20180408-102900 Model](https://drive.google.com/open?id=1R77HmFADxe87GmoLwzfgMu_HY0IhcyBz)

**Implementation:** `facenet.py`
**Input Size:** 160x160 pixels
**Embedding Size:** 512 dimensions (depending on model)

### 3. Classification (SVM)
Linear SVM classifier trained on face embeddings:

- **Algorithm**: Support Vector Classification with linear kernel
- **Probability Estimates**: Enabled for confidence scores
- **Model Storage**: `my_class/my_classifier.pkl` (pickle format)

**Training Script:** `create_classifier_se.py`

---

## Workflow and Usage

### Setup Process

1. **Create Directory Structure**
   ```bash
   bash create_dir_setup.sh
   ```
   This creates: `input_dir/`, `out_dir/`, `my_class/`, `pre_model/`

2. **Download Pre-trained Model**
   - Download FaceNet model from the link in README.md
   - Extract to `pre_model/20180408-102900/`

3. **Prepare MTCNN Weights**
   - Ensure `d_npy/` contains: `det1.npy`, `det2.npy`, `det3.npy`

### Training a New Person

1. **Capture Training Images**
   ```bash
   python capture-images.py
   ```
   - Opens webcam
   - Captures 30 images automatically
   - Default name format: `mehmet_001.jpg` to `mehmet_030.jpg`
   - **Important:** Edit line 36 to change person name
   - Manually organize images into `input_dir/<person_name>/`

2. **Align Face Images**
   ```bash
   python aligndata_first.py
   ```
   - Reads from: `input_dir/<person_name>/`
   - Detects faces using MTCNN
   - Aligns and crops to 182x182
   - Saves to: `out_dir/<person_name>/`
   - Creates alignment log: `out_dir/bounding_boxes_*.txt`

3. **Train Classifier**
   ```bash
   python create_classifier_se.py
   ```
   - Loads aligned images from `out_dir/`
   - Generates embeddings using FaceNet
   - Trains linear SVM classifier
   - Saves model to: `my_class/my_classifier.pkl`

### Running Face Recognition

**Real-time Webcam Recognition:**
```bash
python detect_facese_real_time.py
```
- Opens webcam (device 0)
- Detects faces every 3 frames
- Re-identifies faces every 3 seconds
- Press 'q' to quit

**Video File Recognition:**
```bash
python detect_facese_real_time_with_incFrame.py
```
- Reads from: `test.mp4`
- Processes every 12th frame
- Outputs to: `3F_0726.avi`
- **Important:** Edit line 56 to change input video

---

## Key Configuration Parameters

### MTCNN Detection Settings
```python
minsize = 20              # Minimum face size in pixels
threshold = [0.6, 0.7, 0.7]  # P-Net, R-Net, O-Net thresholds
factor = 0.709            # Scale factor for image pyramid
margin = 44               # Margin around detected face
```
**Location:** All detection scripts (lines 30-34, 63-66)

### FaceNet Settings
```python
image_size = 182          # Aligned face size
input_image_size = 160    # Model input size
batch_size = 512          # Training batch size
```

### TensorFlow GPU Settings
```python
gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=0.6)
```
**Adjustable:** 0.5 in `aligndata_first.py:26`, 0.6 in detection scripts

### Real-time Detection Settings
```python
frame_interval = 3        # Process every Nth frame
findTime = 3              # Re-identify every 3 seconds (detect_facese_real_time.py)
```

---

## Important Code Patterns and Conventions

### 1. TensorFlow Session Management
All scripts use TensorFlow 1.x style sessions:
```python
with tf.Graph().as_default():
    sess = tf.Session(config=tf.ConfigProto(gpu_options=gpu_options))
    with sess.as_default():
        # Your code here
```

### 2. Model Loading Pattern
```python
# Load FaceNet model
modeldir = './pre_model/20180408-102900/20180408-102900.pb'
facenet.load_model(modeldir)

# Get input/output tensors
images_placeholder = tf.get_default_graph().get_tensor_by_name("input:0")
embeddings = tf.get_default_graph().get_tensor_by_name("embeddings:0")
phase_train_placeholder = tf.get_default_graph().get_tensor_by_name("phase_train:0")
```

### 3. Image Preprocessing Pipeline
```python
# 1. Ensure RGB format
if frame.ndim == 2:
    frame = facenet.to_rgb(frame)
frame = frame[:, :, 0:3]

# 2. Detect and crop face
cropped = frame[bb[1]:bb[3], bb[0]:bb[2], :]

# 3. Resize to aligned size
scaled = misc.imresize(cropped, (182, 182), interp='bilinear')

# 4. Resize to model input size
scaled = cv2.resize(scaled, (160, 160), interpolation=cv2.INTER_CUBIC)

# 5. Prewhiten (normalize)
scaled = facenet.prewhiten(scaled)

# 6. Reshape for model
scaled_reshape = scaled.reshape(-1, 160, 160, 3)
```

### 4. Directory Organization Pattern
Training data must be organized by person name:
```
input_dir/
├── john_doe/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── jane_smith/
│   ├── image1.jpg
│   └── ...
```

Person names are read from directory names:
```python
HumanNames = os.listdir("./input_dir")
HumanNames.sort()
```

### 5. Classifier Pickle Format
```python
# Save
with open(classifier_filename, 'wb') as outfile:
    pickle.dump((model, class_names), outfile)

# Load
with open(classifier_filename, 'rb') as infile:
    (model, class_names) = pickle.load(infile)
```

---

## Common Issues and Solutions

### 1. Deprecated Libraries
**Issue:** Uses deprecated `sklearn.externals.joblib` and `scipy.misc`

**Solution:**
```python
# Old (line 21)
from sklearn.externals import joblib

# New (replace with)
import joblib

# Old (scipy.misc.imread, misc.imresize, misc.imsave)
# New (use PIL or cv2 instead)
from PIL import Image
import cv2
```

### 2. TensorFlow Version Compatibility
**Issue:** Code uses TensorFlow 1.x API

**Current State:** Written for TensorFlow 1.x (tf.Session, tf.Graph.as_default())

**Migration Notes:**
- TensorFlow 2.x migration requires significant refactoring
- Use `tf.compat.v1` compatibility layer as temporary solution
- Consider re-training with TensorFlow 2.x SavedModel format

### 3. Python 2/3 Compatibility
**Issue:** Uses `from __future__ import` statements

**Status:** Code is Python 3 compatible but includes Python 2 compatibility imports (lines 1-3 in most files)

### 4. Hardcoded Paths and Names
**Issue:** Many values are hardcoded

**Examples:**
- `capture-images.py:36` - Person name: `"mehmet_00"`
- `detect_facese_real_time_with_incFrame.py:56` - Video input: `'./test.mp4'`
- `detect_facese_real_time_with_incFrame.py:61` - Video output: `'3F_0726.avi'`

**Recommendation:** Convert to command-line arguments using `argparse`

### 5. Exception Handling
**Issue:** Bare except clause in `detect_facese_real_time.py:52`

```python
except :
    print("birşey oldu")  # Turkish: "something happened"
```

**Recommendation:** Always specify exception types for proper error handling

---

## Development Environment Setup

### Recommended Setup
```bash
# Create Anaconda environment
conda create -n tf python=3.6
conda activate tf

# Install dependencies (recommended versions)
pip install tensorflow==1.15.0  # or tensorflow-gpu==1.15.0
pip install opencv-python==4.5.5.64
pip install scikit-learn==0.24.2
pip install scipy==1.5.4
pip install numpy==1.19.5
pip install matplotlib
```

### VS Code Configuration
- Python interpreter: `/home/mehmet/anaconda3/envs/tf/bin/python`
- Debug configurations available for various Python scenarios
- Workspace settings in `.vscode/settings.json`

---

## AI Assistant Guidelines

### When Modifying Code

1. **Preserve Existing Functionality**
   - This is a working legacy system
   - Test thoroughly before suggesting breaking changes
   - Maintain backward compatibility where possible

2. **Handle Deprecations Carefully**
   - `scipy.misc.imread/imresize/imsave` → Use PIL or cv2
   - `sklearn.externals.joblib` → Import joblib directly
   - Document any library version requirements

3. **Improve Hardcoded Values**
   - Convert to command-line arguments
   - Add configuration file support
   - Maintain default values for backward compatibility

4. **Add Proper Error Handling**
   - Replace bare `except:` with specific exceptions
   - Add informative error messages
   - Log errors properly

5. **Modernization Considerations**
   - TensorFlow 2.x migration is non-trivial
   - Consider providing both versions if migrating
   - Document breaking changes clearly

### When Adding Features

1. **Follow Existing Patterns**
   - Use the same TensorFlow session management
   - Follow the established preprocessing pipeline
   - Maintain directory structure conventions

2. **Configuration Parameters**
   - Add new parameters near related existing ones
   - Document default values and acceptable ranges
   - Consider adding to a config file

3. **Testing**
   - Test with actual webcam input
   - Test with various image qualities
   - Verify GPU memory usage doesn't exceed limits

### When Debugging

1. **Common Debug Points**
   - Face detection failures: Check `threshold` and `minsize` parameters
   - Memory errors: Adjust `gpu_memory_fraction`
   - Model loading errors: Verify model path and file existence
   - Classifier errors: Ensure `my_classifier.pkl` exists and is up-to-date

2. **Logging and Output**
   - Scripts print detection counts: "Detected_FaceNum: X"
   - Classification probabilities are printed for debugging
   - FPS is displayed on video output

3. **File Dependencies**
   - Always verify model files exist before loading
   - Check directory structure is complete
   - Ensure image data is properly organized

### Code Quality Improvements

1. **Type Hints**: Add type annotations for better code clarity
2. **Docstrings**: Add comprehensive docstrings to functions
3. **Constants**: Extract magic numbers to named constants
4. **Configuration**: Create a config file for all parameters
5. **CLI Arguments**: Use argparse for all user-configurable values
6. **Logging**: Replace print statements with proper logging
7. **Tests**: Add unit tests for core functions

### Security Considerations

1. **Input Validation**: Validate all file paths and user inputs
2. **Pickle Files**: Be cautious with pickle files (potential security risk)
3. **Model Files**: Verify model file integrity before loading
4. **Camera Access**: Handle camera permission errors gracefully

---

## Performance Optimization Tips

### GPU Utilization
- Adjust `per_process_gpu_memory_fraction` based on available GPU memory
- Monitor GPU usage with `nvidia-smi`
- Use `batch_size` parameter to optimize throughput

### Real-time Performance
- Adjust `frame_interval` to balance accuracy and speed
- Lower `minsize` to detect smaller faces (slower)
- Raise thresholds for faster but less accurate detection

### Memory Management
- Process frames at lower resolution for faster detection
- Limit number of simultaneous faces tracked
- Clear embeddings array between batches

---

## Dataset Information

### Pre-trained Model
- **Dataset**: CASIA-WebFace
- **Identities**: 10,575 different people
- **Images**: 494,414 total images
- **Model Date**: 2018-04-08
- **Architecture**: Inception ResNet v1

### Training Your Own Classifier
- **Minimum Images**: 10-20 per person recommended
- **Image Quality**: Clear, front-facing photos
- **Variety**: Different lighting, expressions, angles
- **Alignment**: Handled automatically by `aligndata_first.py`

---

## Additional Resources

### External Dependencies
- **LFW Dataset** (for testing): http://vis-www.cs.umass.edu/lfw/lfw.tgz
- **FaceNet Paper**: "FaceNet: A Unified Embedding for Face Recognition and Clustering" (Schroff et al., 2015)
- **MTCNN Paper**: "Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks" (Zhang et al., 2016)

### Related Projects
- Original FaceNet implementation: https://github.com/davidsandberg/facenet
- MTCNN implementation: https://github.com/kpzhang93/MTCNN_face_detection_alignment

---

## Git Workflow

### Current Branch
- Active development branch: `claude/add-claude-documentation-xjxik`
- Always commit to feature branches, not main

### Commit Guidelines
- Write clear, descriptive commit messages
- Group related changes in single commits
- Test before committing

### Ignored Files (.gitignore)
- `input_dir/` - Training images
- `pre_model/` - Large model files
- `out_dir/` - Processed images
- `my_class/` - Trained classifiers

---

## Quick Reference Commands

```bash
# Setup
bash create_dir_setup.sh

# Capture training images (edit name first!)
python capture-images.py

# Process training data
python aligndata_first.py

# Train classifier
python create_classifier_se.py

# Run real-time recognition
python detect_facese_real_time.py

# Process video file (edit input path first!)
python detect_facese_real_time_with_incFrame.py
```

---

## Changelog and Version History

This repository appears to be from 2018 with the following commit history:
- `97ac2ff` - Recent update (check git log for details)
- `d4e7288` - fps
- `41b2446`, `4948f25` - Minor updates
- `d99bb95` - gitignore

---

## Contact and Contribution

**Original Author:** Bahattin Urgancı
**License:** MIT License (2018)
**Repository:** Face Recognition System

When contributing:
1. Maintain backward compatibility
2. Test with real hardware (webcam/GPU)
3. Document any new dependencies
4. Update this CLAUDE.md file with significant changes

---

*Last Updated: 2026-01-09*
*This documentation is maintained for AI assistants working with this codebase.*
