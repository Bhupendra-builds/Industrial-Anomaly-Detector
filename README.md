
# Industrial Anomaly Detection

#### *Build a smart visual inspection system using only normal images.*

This application enables anyone—from engineers to shop-floor operators—to build a custom visual inspection system using only normal product images. Upload some good images & generate a Memory Bank -> inspect ypur new image instantly, also receive an anomaly prediction with heatmaps, segmentation masks, and an anomaly score through an intuitive Streamlit dashboard—no AI expertise or model retraining required.

Powered by PatchCore (Anomalib) • PyTorch • Streamlit


---


# Overview

Traditional defect detection systems rely on large datasets containing both **normal** and **defective** images. In real manufacturing, defective samples are often rare, making such systems difficult to build and maintain.

This project demonstrates a practical alternative using **unsupervised anomaly detection**. Instead of learning what defects look like, the system learns what a **normal product** looks like and identifies anything that deviates from it.

The application allows users to create **product-specific memory banks** from normal images, perform anomaly detection on new images, and visualize detected defects through an easy-to-use web interface.

---

# What I Built

This project is more than just running an anomaly detection model. I developed an end-to-end inspection application that includes:

-  Custom Memory Bank generation from user-uploaded normal images
-  PatchCore-based anomaly detection integrated into a web application
-  Real-time anomaly score prediction
-  Heatmap generation for defect localization
-  Pixel-level segmentation masks
-  Product-wise memory bank management for multiple inspection tasks
-  Interactive Streamlit dashboard for a seamless user experience
-  Deployment-ready architecture for local use and Hugging Face Spaces

---

#  How It Works

```text
Normal Images
      │
      ▼
Generate Memory Bank(along with setting threshold)
      │
      ▼
Store Product Features
      │
      ▼
Upload Test Image
      │
      ▼
Compare with Memory Bank
      │
      ▼
Prediction + Anomaly Score + Heatmap + Segmentation Mask
```

---

# Key Features

- ✅ Learns using only **normal images**
- ✅ No model retraining for new products
- ✅ Generate custom memory banks in minutes
- ✅ Supports multiple product-specific memory banks
- ✅ Interactive web dashboard built with Streamlit
- ✅ Visual defect localization using heatmaps
- ✅ Pixel-level segmentation masks
- ✅ Configurable anomaly threshold
- ✅ Fast and lightweight inference
- ✅ Easy deployment on Hugging Face Spaces

---

# 📸 Demo

> Add screenshots or GIFs here.

| Dashboard | Inspection Result |
|-----------|-------------------|
| ![](assets/dashboard.png) | ![](assets/result.png) |

---

# Tech Stack

| Category | Technology |
|----------|------------|
| Programming | Python |
| Deep Learning | PyTorch |
| Anomaly Detection | PatchCore (Anomalib) |
| Web Interface | Streamlit |
| Computer Vision | OpenCV, Pillow |
| Data Processing | NumPy |
| Visualization | Matplotlib |

---

# Project Structure

```text
Industrial-Anomaly-Detector/
│
├── Dashboard1.py              
├── config.py
├── patchcore.py
├── analytics.py
├── database.py
├── utils.py
├── requirements.txt    
├── README.md
│
├── sample_images/
├── Anomaly_Requirement_files/

```


---

# Usage

### 1️⃣ Create a Memory Bank

- Create or select a product.
- Upload multiple **normal images**.
- Click **Generate Memory Bank**.

### 2️⃣ Inspect a Product

- Select the desired memory bank.
- Upload a test image.
- View:
  - Prediction (Normal / Anomaly)
  - Anomaly Score
  - Heatmap
  - Segmentation Mask

---

# Output

For every inspected image, the application provides:

- Original Image
- Normal / Anomaly Prediction
- Anomaly Score
- Heatmap
- Segmentation Mask
- Defect Localization

---

# Applications

- Industrial Quality Inspection
- Manufacturing Defect Detection
- Surface Defect Inspection
- PCB Inspection
- Automated Visual Quality Assurance
- AI-assisted Inspection Systems

---

