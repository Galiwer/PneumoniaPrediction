# 🫁 Pneumonia Detection Streamlit App

A web-based interface for training and predicting pneumonia from chest X-ray images using deep learning.

## 📋 Features

- **🖼️ Image Upload & Prediction**: Upload chest X-ray images and get instant predictions
- **🤖 Model Training**: Retrain the model on your own dataset
- **📊 Real-time Results**: View predictions with confidence scores
- **📈 Training Metrics**: Monitor model performance during training
- **👁️ User-Friendly Interface**: Built with Streamlit for easy interaction

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Virtual environment (optional but recommended)

### Installation

1. **Activate your virtual environment:**
   ```bash
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

```bash
streamlit run streamlit_app.py
```

The app will start at `http://localhost:8501`

## 📖 Usage Guide

### 1. Home Page
- Overview of the application
- Model status and dataset availability
- Quick start instructions

### 2. Predict Page
- Upload a chest X-ray image (JPG, PNG, GIF)
- Click "Analyze Image" to get a prediction
- View results with:
  - Diagnosis (Normal/Pneumonia)
  - Confidence score (0-100%)
  - Raw model output

### 3. Train Model Page
- Adjust number of training epochs (1-20)
- View dataset status
- Click "Start Training" to retrain the model
- Monitor training progress with:
  - Loss curve
  - Accuracy curve
  - Test metrics

### 4. About Page
- Model architecture details
- Dataset information
- Technologies used
- Important disclaimer

## 📁 Directory Structure

```
.
├── streamlit_app.py          # Main Streamlit application
├── src/
│   ├── model.py              # Model architecture
│   ├── train.py              # Training script
│   ├── predict.py            # Prediction script
│   ├── preprocess.py         # Image preprocessing
│   └── dataloader.py         # Data loading
├── Dataset/
│   └── chest_xray/
│       ├── train/            # Training images
│       ├── val/              # Validation images
│       └── test/             # Test images
├── model/
│   └── model.h5              # Trained model weights
└── requirements.txt          # Python dependencies
```

## 🧠 Model Details

**Architecture:** MobileNetV2 with custom classification layers
- Input: 224×224 RGB images
- Output: Binary classification (Normal/Pneumonia)
- Optimizer: Adam
- Loss: Binary Crossentropy

**Data Augmentation:**
- Rotation: ±5°
- Zoom: ±5%
- Rescaling: 1/255

## 📊 Dataset Format

Organize your dataset as follows:

```
Dataset/chest_xray/
├── train/
│   ├── NORMAL/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── PNEUMONIA/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## ⚙️ Configuration

You can modify these paths in `streamlit_app.py`:

```python
MODEL_PATH = 'model/model.h5'
TRAIN_PATH = 'Dataset/chest_xray/train'
VAL_PATH = 'Dataset/chest_xray/val'
TEST_PATH = 'Dataset/chest_xray/test'
```

## 🔧 Troubleshooting

**Model not found:**
- Ensure `model/model.h5` exists
- Run the training page to create a new model

**Dataset not found:**
- Check that `Dataset/chest_xray/` directories exist
- Ensure subdirectories contain NORMAL and PNEUMONIA folders

**Image upload fails:**
- Supported formats: JPG, JPEG, PNG, GIF
- Maximum file size: 200MB (Streamlit default)

**Training is slow:**
- This is normal, especially on CPU
- Consider using GPU acceleration (Apple Silicon, NVIDIA CUDA, etc.)
- Reduce number of epochs for faster testing

## 📝 Requirements

- tensorflow-macos (or tensorflow for other OS)
- numpy
- pandas
- opencv-python
- pillow
- streamlit
- scikit-learn
- matplotlib

See `requirements.txt` for all dependencies with versions.

## ⚠️ Important Disclaimer

**This application is for educational and research purposes only.** It should not be used for actual medical diagnosis. Always consult with qualified healthcare professionals for medical advice and clinical decision-making.

## 🤝 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the Streamlit documentation: https://docs.streamlit.io/
3. Check TensorFlow documentation: https://www.tensorflow.org/

## 📄 License

[Your License Here]

---

**Built with ❤️ using Streamlit and TensorFlow**
