import streamlit as st
import cv2
import numpy as np
import pickle
from PIL import Image
from skimage.feature import graycomatrix,graycoprops,local_binary_pattern
st.set_page_config(page_title="Tomato Leaf Disease Detector🍅",layout="centered")
st.title("🍅 Tomato Leaf Disease & Severity Detector")
st.write("Upload a tomato leaf image or use live webcam to predict disease type and severity.")
with open("stack_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)
# Parameters
img_size = (128, 128)
lower_green = np.array([25, 40, 40])
upper_green = np.array([95, 255, 255])
min_leaf_area = 1500  
distances = [1, 2, 3]
angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
lbp_points = 24
lbp_radius = 3
hist_size = 32
hist_range = [0, 256]
def extract_features(img):
    img=cv2.resize(img,img_size)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,lower_green,upper_green)
    mask_inv=cv2.bitwise_not(mask)
    segmented=cv2.bitwise_and(img,img,mask=mask_inv)
    total_pixels=img_size[0]*img_size[1]
    green_pixels=np.count_nonzero(mask)
    green_ratio=green_pixels/total_pixels
    damage_percent=(total_pixels-green_pixels)/total_pixels*100
    if damage_percent<10:
        severity="Healthy 🌿"
    elif damage_percent<30:
        severity="Mild 🍃"
    elif damage_percent<=75:
        severity="Moderate 🍂"
    else:
        severity="Severe 🔥"
    leaf_area = np.count_nonzero(segmented)
    if leaf_area< min_leaf_area or green_ratio< 0.1:
        return None, "Not a tomato leaf ❌", None, None, None
    R,G,B=cv2.split(segmented)
    color_moments=[np.mean(R),np.std(R),np.mean(G),np.std(G),np.mean(B),np.std(B)]
    hist_R=cv2.calcHist([R],[0],None,[hist_size],hist_range).flatten()
    hist_G=cv2.calcHist([G],[0],None,[hist_size],hist_range).flatten()
    hist_B=cv2.calcHist([B],[0],None,[hist_size],hist_range).flatten()
    for h in [hist_R,hist_G,hist_B]:
        h/=h.sum() if h.sum()!= 0 else 1
    color_feat=color_moments+hist_R.tolist()+hist_G.tolist()+hist_B.tolist()
    gray=cv2.cvtColor(segmented,cv2.COLOR_BGR2GRAY)
    gray_64=(gray/4).astype(np.uint8)
    glcm=graycomatrix(gray_64,distances=distances,angles=angles,levels=64,symmetric=True,normed=True)
    glcm_feats=[]
    for prop in ['contrast','homogeneity']:
        glcm_feats.extend(graycoprops(glcm, prop).flatten())
    lbp=local_binary_pattern(gray,lbp_points,lbp_radius,method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(),bins=np.arange(0,lbp_points+3),range=(0,lbp_points+2))
    lbp_hist = lbp_hist.astype(float) / lbp_hist.sum()
    texture_feat=glcm_feats+lbp_hist.tolist()
    _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)>0:
        cnt=max(contours,key=cv2.contourArea)
        area=cv2.contourArea(cnt)
        perimeter=cv2.arcLength(cnt, True)
        circularity=4*np.pi*(area/(perimeter**2)) if perimeter!= 0 else 0
    else:
        area=perimeter=circularity=0
    shape_feat=[area,perimeter,circularity]
    full_features=np.array(color_feat+texture_feat+shape_feat).reshape(1,-1)
    return full_features,severity,segmented,mask,mask_inv
option=st.selectbox("Select input method:",["Upload Image","Live Webcam"])
if option=="Upload Image":
    uploaded_file=st.file_uploader("Upload Leaf Image", type=["jpg","png","jpeg"])
    if uploaded_file is not None:
        image_bytes=np.asarray(bytearray(uploaded_file.read()),dtype=np.uint8)
        img=cv2.imdecode(image_bytes,cv2.IMREAD_COLOR)
        st.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),caption="Uploaded Image",width=300)
        with st.spinner("Analyzing leaf..."):
            features,severity,segmented,mask,mask_inv=extract_features(img)
            if features is None:
                st.error(severity)
            else:
                pred=model.predict(features)
                disease=encoder.inverse_transform(pred)[0]
                st.success(f"Disease: **{disease}**")
                st.info(f"Severity: **{severity}**")
                col1,col2,col3=st.columns(3)
                with col1:
                    st.image(cv2.cvtColor(mask,cv2.COLOR_GRAY2RGB),caption="Green Mask",width=200)
                with col2:
                    st.image(cv2.cvtColor(mask_inv,cv2.COLOR_GRAY2RGB),caption="Inverted Mask",width=200)
                with col3:
                    st.image(cv2.cvtColor(segmented,cv2.COLOR_BGR2RGB),caption="Segmented Leaf",width=200)

elif option=="Live Webcam":
    st.write("📸 Click below to capture a leaf from your webcam.")
    img_file_buffer=st.camera_input("Capture Leaf Image")
    if img_file_buffer is not None:
        img=np.array(Image.open(img_file_buffer))
        st.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),caption="Captured Image",width=300)
        features,severity,segmented,mask,mask_inv=extract_features(img)
        if features is None:
            st.error(severity)
        else:
            pred=model.predict(features)
            disease=encoder.inverse_transform(pred)[0]
            st.success(f"Disease: **{disease}**")
            st.info(f"Severity: **{severity}**")
            col1,col2,col3=st.columns(3)
            with col1:
                st.image(cv2.cvtColor(mask,cv2.COLOR_GRAY2RGB),caption="Green Mask",width=200)
            with col2:
                st.image(cv2.cvtColor(mask_inv,cv2.COLOR_GRAY2RGB),caption="Inverted Mask",width=200)
            with col3:
                st.image(cv2.cvtColor(segmented,cv2.COLOR_BGR2RGB),caption="Segmented Leaf",width=200)
