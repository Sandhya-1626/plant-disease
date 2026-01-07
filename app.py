import streamlit as st
import os
import base64
from predict import Predictor
from PIL import Image

# Set page config
st.set_page_config(
    page_title="PlantCare AI - Disease Detection",
    page_icon="🌿",
    layout="centered"
)

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_png_as_page_bg(bin_file):
    bin_str = get_base64_of_bin_file(bin_file)
    page_bg_img = '''
    <style>
    .stApp {
        background-image: url("data:image/png;base64,%s");
        background-size: cover;
        background-attachment: fixed;
    }
    
    /* Glassmorphism card */
    .main .block-container {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 40px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.18);
        margin-top: 50px;
        margin-bottom: 50px;
        color: white;
    }
    
    h1, h2, h3, p {
        color: #ffffff !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    .stButton>button {
        background-color: #2e7d32;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        background-color: #1b5e20;
        transform: scale(1.05);
    }
    
    .status-healthy {
        color: #00ff00;
        font-weight: bold;
        font-size: 24px;
    }
    
    .status-diseased {
        color: #ff4b4b;
        font-weight: bold;
        font-size: 24px;
    }
    </style>
    ''' % bin_str
    st.markdown(page_bg_img, unsafe_allow_html=True)

# Main Application
def main():
    if os.path.exists("background.png"):
        set_png_as_page_bg("background.png")
    
    st.title("🌿 PlantCare AI")
    st.subheader("Detect plant diseases instantly using Machine Learning")
    
    st.markdown("---")
    
    # Check if model exists
    model_exists = os.path.exists("models/plant_disease_model.h5")
    
    if not model_exists:
        st.warning("⚠️ Model not found! Please run the training script (`python train.py`) first to build the AI model.")
        st.info("The training process will use the PlantVillage dataset to learn how to identify different leaf conditions.")
    
    uploaded_file = st.file_uploader("Upload a plant leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Save image locally for prediction
        temp_img_path = "temp_query.jpg"
        with open(temp_img_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Display uploaded image
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_container_width=True)
        
        if st.button("Analyze Leaf"):
            if model_exists:
                with st.spinner("Analyzing..."):
                    try:
                        predictor = Predictor()
                        result = predictor.predict(temp_img_path)
                        
                        st.markdown("### Analysis Results")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write(f"**Plant Name:** {result['plant']}")
                            st.write(f"**Condition:** {result['disease']}")
                            
                        with col2:
                            status_class = "status-healthy" if result['status'] == "Healthy" else "status-diseased"
                            st.markdown(f"**Status:** <span class='{status_class}'>{result['status']}</span>", unsafe_allow_html=True)
                            st.write(f"**Confidence:** {result['confidence']}")
                            
                    except Exception as e:
                        st.error(f"Error during analysis: {e}")
            else:
                st.error("Cannot analyze: Model missing.")

    st.markdown("---")
    st.markdown("<p style='text-align: center;'>Built with ❤️ for Agricultural Innovation</p>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
