import streamlit as st
import os
import sys
from pathlib import Path
import tensorflow as tf
from PIL import Image
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.model import model as create_model
from src.dataloader import dataloader as dl
from src.train import train as train_model
from src.preprocess import preprocess

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / 'model'
MODEL_PATH = str(MODEL_DIR / 'model.h5')
TRAIN_PATH = 'Dataset/chest_xray/train'
VAL_PATH = 'Dataset/chest_xray/val'
TEST_PATH = 'Dataset/chest_xray/test'

# Page configuration
st.set_page_config(
    page_title="Pneumonia Detector",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 0.5rem;
        text-align: center;
        font-size: 1.3rem;
        font-weight: bold;
    }
    .pneumonia {
        background-color: #ffcccc;
        color: #cc0000;
    }
    .normal {
        background-color: #ccffcc;
        color: #00aa00;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🫁 Pneumonia Prediction System</h1>', unsafe_allow_html=True)

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select a page", ["Home", "Predict", "Train Model", "About"])

# Initialize session state for model
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False


def load_model():
    """Load the trained model"""
    try:
        if os.path.exists(MODEL_PATH):
            # Check if file is empty or corrupted
            if os.path.getsize(MODEL_PATH) == 0:
                st.error(f"⚠️ Model file is empty or corrupted at {MODEL_PATH}")
                st.info("Please train the model first using the 'Train Model' page.")
                return None
            
            st.session_state.model = tf.keras.models.load_model(MODEL_PATH)
            st.session_state.model_loaded = True
            return st.session_state.model
        else:
            st.error(f"❌ Model not found at {MODEL_PATH}")
            st.info("Please train the model first using the 'Train Model' page.")
            return None
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.info("This may happen if:\n- The model file is corrupted\n- The model needs to be retrained\n- Click the 'Train Model' page to create a new model")
        return None


def preprocess_image(image):
    """Preprocess image for prediction"""
    try:
        # Resize image
        img = image.resize((224, 224))
        # Convert to RGB if needed
        if img.mode != 'RGB':
            img = img.convert('RGB')
        # Normalize
        img_array = np.array(img) / 255.0
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        st.error(f"Error preprocessing image: {e}")
        return None


def predict_pneumonia(image):
    """Predict pneumonia from image"""
    if st.session_state.model is None:
        st.session_state.model = load_model()
    
    if st.session_state.model is None:
        return None
    
    try:
        img_array = preprocess_image(image)
        if img_array is None:
            return None
        
        prediction = st.session_state.model.predict(img_array, verbose=0)[0][0]
        
        if prediction > 0.5:
            result = "Pneumonia Detected"
            confidence = float(prediction)
            color = "pneumonia"
        else:
            result = "Normal"
            confidence = float(1 - prediction)
            color = "normal"
        
        return {
            "result": result,
            "confidence": confidence,
            "color": color,
            "raw_prediction": float(prediction)
        }
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return None


def run_training_console(epochs, status_placeholder, progress_bar, epoch_placeholder):
    def on_stage(message, progress=None):
        status_placeholder.info(message)
        if progress is not None:
            progress_bar.progress(progress)

    def on_epoch(epoch, logs):
        epoch_placeholder.metric(
            f"Epoch {epoch + 1}",
            f"loss {logs.get('loss', 0):.4f} | acc {logs.get('accuracy', 0):.4f}",
        )

    status_placeholder.info("Training started. The bar below will update by stage and epoch.")
    result = train_model(epochs, on_stage=on_stage, on_epoch=on_epoch)
    progress_bar.progress(100)
    return result


# HOME PAGE
if page == "Home":
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📋 About This App")
        st.info("""
        This application uses a deep learning model (MobileNetV2) to predict whether 
        a chest X-ray shows signs of pneumonia or is normal.
        
        **Features:**
        - 🖼️ Upload and analyze chest X-ray images
        - 🤖 Real-time prediction with confidence scores
        - 📊 Model training on custom datasets
        - 📈 Performance metrics and statistics
        """)
    
    with col2:
        st.subheader("🎯 How to Use")
        st.markdown("""
        1. **Navigate** using the sidebar menu
        2. **Predict**: Upload a chest X-ray image for analysis
        3. **Train**: Retrain the model with your dataset
        4. **View** results with confidence scores
        
        **Model Details:**
        - Architecture: MobileNetV2
        - Input Size: 224×224 pixels
        - Output: Binary classification (Normal/Pneumonia)
        """)
    
    st.divider()
    
    # Model status
    col1, col2, col3 = st.columns(3)
    
    # Check model validity
    model_exists = os.path.exists(MODEL_PATH)
    model_size = os.path.getsize(MODEL_PATH) if model_exists else 0
    model_valid = model_size > 1000
    
    with col1:
        if model_valid:
            st.metric("Model Status", "✅ Ready")
        else:
            st.metric("Model Status", "⚠️ Needs Training")
    with col2:
        st.metric("Dataset", "Available" if os.path.exists(TRAIN_PATH) else "Not Found")
    with col3:
        st.metric("Version", "1.0")
    
    if not model_valid and model_size == 0:
        st.info("""
        🚀 **Get Started:** Your model file is empty. Click on the **Train Model** tab to train the model 
        and start making predictions!
        """)


# PREDICT PAGE
elif page == "Predict":
    st.subheader("🔍 Pneumonia Prediction")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write("### Upload Chest X-ray Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "gif"],
            help="Upload a chest X-ray image (JPG, PNG, or GIF)"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
    
    with col2:
        st.write("### Prediction Result")
        
        # Check if model exists and is valid
        model_size = os.path.getsize(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0
        model_valid = model_size > 1000  # Model files should be much larger than 1KB
        
        if not model_valid:
            st.error("❌ Model Not Ready")
            st.warning("""
            The trained model is not available. You need to train the model first.
            
            **Steps to proceed:**
            1. Go to the **Train Model** page
            2. Click "Start Training" to train the model
            3. Come back to Predict once training is complete
            """)
            if st.button("📊 Go to Train Model Page"):
                st.switch_page("pages/03_train_model.py") if os.path.exists("pages/03_train_model.py") else st.info("Navigate using the sidebar menu")
        elif uploaded_file is not None:
            if st.button("🔬 Analyze Image", key="predict_btn"):
                with st.spinner("Analyzing image..."):
                    result = predict_pneumonia(image)
                
                if result:
                    # Display result in colored box
                    result_class = result["color"]
                    result_text = f"""
                    **Diagnosis:** {result['result']}
                    
                    **Confidence:** {result['confidence']:.2%}
                    """
                    st.markdown(f'<div class="result-box {result_class}">{result["result"]}</div>', 
                                unsafe_allow_html=True)
                    
                    # Show confidence
                    st.write(f"\n**Confidence Score:** {result['confidence']:.2%}")
                    
                    # Confidence bar
                    st.progress(result['confidence'])
                    
                    # Additional info
                    st.info(f"Raw Model Output: {result['raw_prediction']:.4f}")
                    st.success("✅ Analysis complete!")
        else:
            st.warning("👆 Please upload an image to get started")


# TRAIN PAGE
elif page == "Train Model":
    st.subheader("🤖 Model Training")
    
    st.info("""
    **Note:** Training will use the dataset from the following directories:
    - Training: `Dataset/chest_xray/train`
    - Validation: `Dataset/chest_xray/val`
    - Testing: `Dataset/chest_xray/test`
    
    Make sure these directories exist and contain NORMAL and PNEUMONIA subdirectories.
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        epochs = st.slider("Number of Epochs", min_value=1, max_value=20, value=5)
        st.write(f"**Selected Epochs:** {epochs}")
    
    with col2:
        st.write("### Dataset Status")
        train_exists = os.path.exists(TRAIN_PATH)
        val_exists = os.path.exists(VAL_PATH)
        test_exists = os.path.exists(TEST_PATH)
        
        st.metric("Training Data", "✅" if train_exists else "❌")
        st.metric("Validation Data", "✅" if val_exists else "❌")
        st.metric("Test Data", "✅" if test_exists else "❌")
    
    if train_exists and val_exists and test_exists:
        if st.button("🚀 Start Training", key="train_btn"):
            st.warning("⏳ Training in progress... This may take a while.")
            progress_bar = st.progress(0)
            status_text = st.empty()
            epoch_placeholder = st.empty()
            
            try:
                result = run_training_console(
                    epochs,
                    status_text,
                    progress_bar,
                    epoch_placeholder,
                )

                status_text.success("✅ Training completed!")
                st.session_state.model = None
                st.session_state.model_loaded = False

                st.success("✅ Model trained and saved successfully!")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Test Loss", f"{result['loss']:.4f}")
                with col2:
                    st.metric("Test Accuracy", f"{result['accuracy']:.2%}")
                with col3:
                    st.metric("Model Path", MODEL_PATH)
                
            except Exception as e:
                st.error(f"❌ Training failed: {str(e)}")
                progress_bar.progress(0)
                status_text.text("Training failed")
    else:
        st.error("❌ Required dataset directories not found. Please ensure the following paths exist:")
        st.code(f"""
{TRAIN_PATH}/NORMAL
{TRAIN_PATH}/PNEUMONIA
{VAL_PATH}/NORMAL
{VAL_PATH}/PNEUMONIA
{TEST_PATH}/NORMAL
{TEST_PATH}/PNEUMONIA
        """)


# ABOUT PAGE
elif page == "About":
    st.subheader("ℹ️ About the Pneumonia Detection System")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write("### Model Architecture")
        st.markdown("""
        **Base Model:** MobileNetV2
        - Pretrained on ImageNet
        - Lightweight and efficient
        
        **Custom Layers:**
        - Global Average Pooling
        - Dense Layer (128 units)
        - Dropout (0.5)
        - Output Layer (Sigmoid)
        
        **Optimizer:** Adam
        **Loss Function:** Binary Crossentropy
        """)
    
    with col2:
        st.write("### Dataset Information")
        st.markdown("""
        **Classes:** 2
        - Normal
        - Pneumonia
        
        **Image Size:** 224×224 pixels
        **Color Mode:** RGB
        
        **Data Augmentation:**
        - Rotation: ±5°
        - Zoom: ±5%
        """)
    
    st.divider()
    st.write("### Technologies Used")
    tech_cols = st.columns(4)
    with tech_cols[0]:
        st.write("**TensorFlow**")
        st.write("Deep Learning")
    with tech_cols[1]:
        st.write("**Streamlit**")
        st.write("Web Interface")
    with tech_cols[2]:
        st.write("**OpenCV**")
        st.write("Image Processing")
    with tech_cols[3]:
        st.write("**Python**")
        st.write("Programming")
    
    st.divider()
    
    st.info("""
    **⚠️ Disclaimer:** This application is for educational and research purposes only. 
    It should not be used for actual medical diagnosis. Always consult with qualified 
    healthcare professionals for medical advice and diagnosis.
    """)
    
    st.write(f"**Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
