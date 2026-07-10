import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import os
from PIL import Image
import io

# Set page title and favicon
st.set_page_config(
    page_title="Bone Fracture Detection",
    page_icon="🦴",
    layout="wide"
)

# Function to preprocess image (same as in the notebook)
def preprocess_image(img, target_size=(128, 128)):
    """
    Processes an image for input to the neural network models.
    
    Processing steps:
    1. Convert to grayscale
    2. Resize to target dimensions
    3. Normalize pixel values to [0, 1]
    4. Add channel dimension
    
    Parameters:
        img: Image to process (numpy array or PIL Image)
        target_size (tuple): Desired dimensions (height, width) for the processed image.
                            Default is (128, 128).
    
    Returns:
        numpy.ndarray: Processed image with shape (1, height, width, 1) and values in range [0, 1].
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(img, Image.Image):
        img = np.array(img)
    
    # Convert to grayscale if the image has 3 channels
    if len(img.shape) == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Resize to target size
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values to [0, 1]
    img = img / 255.0
    
    # Add channel dimension
    img = np.expand_dims(img, axis=-1)
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img

# Load the model
@st.cache_resource
def load_fracture_model():
    model_path = os.path.join('models', 'custom_cnn_v2_5_retrained.h5')
    return load_model(model_path)

# Main function
def main():
    # Add a title and description
    st.title("Bone Fracture Detection")
    st.markdown("""
    This application uses a deep learning model to detect fractures in X-ray images.
    Upload an X-ray image to get a prediction.
    """)
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    # File uploader in the first column
    with col1:
        st.subheader("Upload X-ray Image")
        uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            # Display the uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-ray Image", use_column_width=True)
            
            # Add a button to make prediction
            if st.button("Detect Fracture"):
                with st.spinner("Analyzing image..."):
                    # Load model
                    try:
                        model = load_fracture_model()
                        
                        # Preprocess the image
                        processed_img = preprocess_image(image, target_size=(384, 384))
                        
                        # Make prediction
                        prediction = model.predict(processed_img)[0][0]
                        
                        # Display results in the second column
                        with col2:
                            st.subheader("Detection Results")
                            
                            # Create a progress bar for the prediction
                            fracture_probability = float(prediction)
                            st.markdown(f"### Fracture Probability: {fracture_probability:.2%}")
                            st.progress(fracture_probability)
                            
                            # Display the prediction result
                            if fracture_probability > 0.5:
                                st.error("⚠️ **Fracture Detected**")
                                st.markdown("The model has detected a potential fracture in the X-ray image.")
                            else:
                                st.success("✅ **No Fracture Detected**")
                                st.markdown("The model did not detect a fracture in the X-ray image.")
                            
                            st.markdown("""
                            ### Disclaimer
                            This is an AI-assisted tool and should not replace professional medical diagnosis.
                            Always consult with a healthcare professional for proper medical advice.
                            """)
                    
                    except Exception as e:
                        st.error(f"Error loading model or making prediction: {e}")
    
    # Information in the second column when no image is uploaded
    with col2:
        if uploaded_file is None:
            st.subheader("How to Use")
            st.markdown("""
            1. Upload an X-ray image using the file uploader on the left
            2. Click the "Detect Fracture" button
            3. View the results on this panel
            
            ### About the Model
            This model was trained on the MURA dataset of musculoskeletal radiographs.
            It can detect fractures in various body parts including:
            - Elbow
            - Finger
            - Forearm
            - Hand
            - Humerus
            - Shoulder
            - Wrist
            
            ### Disclaimer
            This is an AI-assisted tool and should not replace professional medical diagnosis.
            Always consult with a healthcare professional for proper medical advice.
            """)

# Run the app
if __name__ == "__main__":
    main()