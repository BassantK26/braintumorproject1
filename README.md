# Brain Tumor Detection System with Volume Measurement

## Project Overview

This project was developed as part of my Computer Science graduation project at the Arab Open University (AOU).

The main idea is to develop a web application that uses deep learning to assist in brain MRI analysis. The system combines tumor classification, segmentation, visual explanation, and tumor measurement in one application.

## Main Features

- Upload brain MRI images.
- Classify images into four categories:
  - Glioma
  - Meningioma
  - Pituitary Tumor
  - No Tumor
- Display prediction confidence and class probabilities.
- Generate tumor segmentation masks.
- Visualize important image regions using Grad-CAM.
- Estimate the percentage of the image occupied by the tumor.
- Calculate 3D tumor volume using NIfTI files.
- Generate downloadable PDF reports.
- Create user accounts and securely manage login.
- View previous analysis history.

## Classification Model

The classification model uses MobileNetV2 with transfer learning to classify brain MRI images into four categories.

The model achieved a test accuracy of 89.10%.

## Segmentation Model

A U-Net model is used to identify the tumor region and generate a binary segmentation mask.

Segmentation is performed when the classification model predicts a tumor.

The model achieved a soft Dice coefficient of 86.21% and a pixel accuracy of 99.56%.

## Explainable AI

Grad-CAM is used to highlight the image regions that influence the classification model's prediction.

This provides a visual explanation of the model's decision rather than presenting only the predicted class and confidence score.

## Tumor Area Estimation

The system estimates the tumor area as a percentage of the total image area using the predicted segmentation mask.

This represents a two-dimensional measurement rather than the actual tumor volume.

## 3D Tumor Volume Measurement

The application also includes a separate feature for calculating tumor volume using a 3D MRI scan and its corresponding segmentation mask in NIfTI format.

Two measurement modes are available:

### Automatic Mode

Supports predefined segmentation protocols for glioma, meningioma, and pituitary tumors.

### Custom Mode

Allows users to inspect the available segmentation labels and select the labels corresponding to the tumor region.

The volume is calculated using the number of selected tumor voxels and their physical dimensions. The final result is displayed in cubic centimeters (cm³).

This feature requires an existing 3D segmentation mask and does not automatically generate one.

## Model Performance

| Metric | Result |
|---|---:|
| Classification Test Accuracy | 89.10% |
| Segmentation Soft Dice | 86.21% |
| Segmentation Pixel Accuracy | 99.56% |
| Mean Thresholded Dice | 82.72% |

## Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- U-Net
- Grad-CAM
- Flask
- HTML, CSS and JavaScript
- SQLite and SQLAlchemy
- NumPy
- NiBabel
- Matplotlib
- ReportLab
- Microsoft Azure
- GitHub

## Deployment

The application is deployed on a Microsoft Azure virtual machine using Gunicorn, Nginx, and HTTPS.

[Access the Web Application](https://brain-tumor-bassant.spaincentral.cloudapp.azure.com/login)

## Limitations and Future Work

Although the system achieved promising results, its performance may vary when using MRI images from different sources, scanning protocols, or image qualities.

Future improvements include:

- Training with larger and more diverse datasets.
- Improving classification and segmentation performance.
- Supporting automatic 3D tumor segmentation.
- Conducting further testing with medical professionals.
- Evaluating the system using more independent clinical data.

## Medical Disclaimer

This application was developed for academic and research purposes. It is intended to assist in MRI analysis and should not be used as a replacement for professional medical diagnosis.

## Author

**Bassant Ahmed Assem**

Computer Science Graduation Project

Arab Open University – Egypt

Academic Year 2026/2027

**Supervisor:** Dr. Eid Emary
