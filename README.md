# End-to-End Flood Detection Pipeline

A complete Python-based workflow for training flood detection models using **YOLOv8 Segmentation** and **UNet++**.

## 📋 Project Structure

```
flood_detection/
├── data/                          # Original dataset
│   ├── train/
│   │   ├── img/                  # Training images
│   │   └── ann/                  # JSON annotations
│   ├── validation/
│   └── test/
├── scripts/                       # Training and processing scripts
│   ├── 1_convert_json_to_masks.py
│   ├── 2_organize_dataset.py
│   ├── 3_create_data_yaml.py
│   ├── 4_train_yolov8.py
│   ├── 5_inference.py
│   └── 6_train_unet.py
├── models/                        # Model architectures
│   └── unet_models.py
├── utils/                         # Utility functions
│   └── dataset.py
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Conversion

Convert JSON annotations with bitmap data to segmentation masks:

```bash
python scripts/1_convert_json_to_masks.py \
    --data_root data \
    --output_root processed_data \
    --splits train validation test
```

**What this does:**

- Decodes bitmap data from JSON files
- Creates PNG segmentation masks
- Maps classes to integer IDs
- Saves class mapping configuration

**Your JSON Structure:**

```json
{
  "size": {"height": 3000, "width": 4000},
  "objects": [
    {
      "classTitle": "water",
      "geometryType": "bitmap",
      "bitmap": {
        "data": "<base64_encoded_png>",
        "origin": [x, y]
      }
    }
  ]
}
```

**Class Mapping:**

- 0: background
- 1: water (flood)
- 2: building non-flooded
- 3: building flooded
- 4: road non-flooded
- 5: road flooded
- 6: tree
- 7: grass
- 8: vehicle
- 9: pool

### 3. Dataset Organization

Organize files into train/val/test splits (70/20/10):

```bash
python scripts/2_organize_dataset.py \
    --data_root data \
    --processed_root processed_data \
    --output_root organized_data \
    --train_ratio 0.7 \
    --val_ratio 0.2 \
    --test_ratio 0.1 \
    --seed 42
```

**Output Structure:**

```
organized_data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── masks/
│   ├── train/
│   ├── val/
│   └── test/
└── split_info.json
```

### 4. Configuration

Generate `data.yaml` for YOLOv8:

```bash
python scripts/3_create_data_yaml.py \
    --data_root organized_data \
    --output data.yaml \
    --simple  # Also creates simplified binary version
```

**data.yaml:**

```yaml
path: /path/to/organized_data
train: images/train
val: images/val
test: images/test
nc: 9 # Number of classes
names:
  1: water
  2: building non-flooded
  # ... etc
```

## 🎯 Training

### Option 1: YOLOv8 Segmentation

Train YOLOv8-seg model (recommended for real-time applications):

```bash
python scripts/4_train_yolov8.py \
    --data data.yaml \
    --model n \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --device 0
```

**Model Sizes:**

- `n` (nano): Fastest, lowest accuracy
- `s` (small): Balanced speed/accuracy
- `m` (medium): Good accuracy
- `l` (large): High accuracy
- `x` (xlarge): Best accuracy, slowest

**Training Parameters:**

- `--epochs`: Number of training epochs (default: 100)
- `--imgsz`: Input image size (default: 640)
- `--batch`: Batch size (default: 16)
- `--device`: GPU device (0, 1, ...) or 'cpu'

**Output:**

```
runs/segment/flood_detection/
├── weights/
│   ├── best.pt
│   └── last.pt
├── results.png
├── confusion_matrix.png
└── ...
```

### Option 2: UNet++

Train UNet++ model (better for medical/satellite imagery):

```bash
python scripts/6_train_unet.py \
    --model unetplusplus \
    --data_root organized_data \
    --num_classes 2 \
    --epochs 100 \
    --batch_size 8 \
    --lr 0.001 \
    --image_size 256 \
    --device cuda
```

**Architecture Options:**

- `unetplusplus`: UNet++ (recommended)
- `unet`: Standard UNet

**Training Features:**

- Combined Cross-Entropy + Dice Loss
- Adam optimizer with learning rate scheduling
- Data augmentation (flips, rotations, elastic transforms)
- TensorBoard logging
- Automatic best model saving

**Monitor Training:**

```bash
tensorboard --logdir runs/
```

## 🔍 Inference

### YOLOv8 Inference

**Single Image:**

```bash
python scripts/5_inference.py \
    --model runs/segment/flood_detection/weights/best.pt \
    --source path/to/image.jpg \
    --output predictions \
    --conf 0.25
```

**Directory of Images:**

```bash
python scripts/5_inference.py \
    --model runs/segment/flood_detection/weights/best.pt \
    --source path/to/images/ \
    --output predictions \
    --conf 0.25
```

**Validation:**

```bash
python scripts/5_inference.py \
    --model runs/segment/flood_detection/weights/best.pt \
    --validate \
    --data data.yaml
```

### UNet++ Inference

Create a simple inference script:

```python
import torch
import cv2
from models.unet_models import get_model
from utils.dataset import get_validation_augmentation

# Load model
model = get_model('unetplusplus', in_channels=3, num_classes=2)
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load and preprocess image
image = cv2.imread('test_image.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

transform = get_validation_augmentation(image_size=256)
transformed = transform(image=image)
input_tensor = transformed['image'].unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(input_tensor)
    pred_mask = torch.argmax(output, dim=1).squeeze().numpy()
```

## 📊 Evaluation Metrics

Both models provide:

- **IoU (Intersection over Union)**: Measures overlap between prediction and ground truth
- **Dice Score**: Harmonic mean of precision and recall
- **Pixel Accuracy**: Percentage of correctly classified pixels
- **mAP (YOLOv8)**: Mean Average Precision across classes

## 🎨 Visualization

The inference script automatically generates:

1. **Original Image**: Input image
2. **Segmentation Mask**: Colored prediction mask
3. **Overlay**: Transparent overlay on original

Example output saved to `predictions/` directory.

## 🔧 Customization

### Adjust Class Mapping

Edit in `scripts/1_convert_json_to_masks.py`:

```python
class_mapping = {
    'water': 1,           # Your main class
    'building': 2,        # Add/remove classes
    # ... more classes
}
```

### Binary Flood Detection

For simple flood/no-flood classification:

```python
# In 1_convert_json_to_masks.py
class_mapping = {
    'water': 1,
    'building flooded': 1,
    'road flooded': 1,
    # All flood-related classes -> 1
}
```

Then use `--num_classes 2` when training.

### Training Hyperparameters

**YOLOv8:**

- Adjust learning rate: `lr0` parameter in training script
- Change augmentation: Modify in ultralytics config
- Multi-GPU: `--device 0,1,2,3`

**UNet++:**

- Adjust loss weights in `CombinedLoss`
- Modify augmentation in `utils/dataset.py`
- Change architecture depth: `base_filters` parameter

## 📈 Performance Tips

### For Better Accuracy:

1. Use larger model (YOLOv8-m or -l)
2. Increase image size (640 → 1280)
3. Train for more epochs
4. Add more data augmentation
5. Use ensemble of models

### For Faster Training:

1. Use mixed precision: `amp=True` in YOLOv8
2. Reduce image size
3. Use smaller batch size if OOM
4. Use YOLOv8-n or -s

### For Inference Speed:

1. Export to ONNX/TensorRT
2. Use YOLOv8-n
3. Reduce image size
4. Use GPU inference

## 🐛 Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size
--batch 8  # or 4

# Reduce image size
--imgsz 512  # or 416
```

### No Masks Detected

- Check confidence threshold: `--conf 0.1`
- Verify class mapping is correct
- Ensure model is trained properly

### Poor Performance

- Check data quality
- Verify masks are correctly generated
- Try different model architectures
- Increase training epochs

## 📚 References

### YOLOv8 Segmentation

- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [YOLOv8 Paper](https://arxiv.org/abs/2305.09972)

### UNet++

- [UNet++ Paper](https://arxiv.org/abs/1807.10165)
- [Original UNet Paper](https://arxiv.org/abs/1505.04597)

## 📝 Dataset Format

Your Supervisely format dataset is automatically handled. The pipeline supports:

- **Bitmap annotations**: Compressed PNG data in JSON
- **Multiple classes**: Multi-class segmentation
- **Large images**: 3000x4000 resolution (automatically resized)

## 🤝 Contributing

Feel free to:

- Add new model architectures
- Improve data augmentation
- Add more evaluation metrics
- Create deployment scripts

## 📄 License

This project structure is for educational purposes. Please check individual component licenses:

- Ultralytics YOLOv8: AGPL-3.0
- PyTorch: BSD

## 🎓 Citation

If you use this pipeline, please cite the original papers:

```bibtex
@article{zhou2018unet++,
  title={Unet++: A nested u-net architecture for medical image segmentation},
  author={Zhou, Zongwei and Rahman Siddiquee, Md Mahfuzur and Tajbakhsh, Nima and Liang, Jianming},
  journal={DLMIA/ML-CDS@MICCAI},
  year={2018}
}

@software{yolov8_ultralytics,
  author = {Glenn Jocher and Ayush Chaurasia and Jing Qiu},
  title = {Ultralytics YOLOv8},
  version = {8.0.0},
  year = {2023}
}
```

## 💡 Tips for Your Dataset

Based on your dataset characteristics:

1. **High Resolution** (3000x4000): Models will automatically resize. Consider training at multiple scales.

2. **Bitmap Format**: Already handled by conversion script. The decoder properly handles origin coordinates.

3. **Multiple Classes**: The pipeline supports multi-class segmentation. You can simplify to binary if needed.

4. **Unbalanced Classes**: Consider using weighted loss or focal loss for rare classes.

## 🚀 Next Steps

1. Run data conversion: `python scripts/1_convert_json_to_masks.py`
2. Organize dataset: `python scripts/2_organize_dataset.py`
3. Create config: `python scripts/3_create_data_yaml.py`
4. Start training: Choose YOLOv8 or UNet++
5. Evaluate results: `python scripts/5_inference.py --validate`
6. Deploy model: Use for real-time flood detection

Good luck with your flood detection project! 🌊
