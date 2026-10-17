# Brain Tumor Detection System

A deep learning web application for brain tumor classification, tumor segmentation, and explainable AI visualization using brain MRI images.

## Features

- Brain MRI image upload
- Four-class brain tumor classification:
  - Glioma
  - Meningioma
  - No Tumor
  - Pituitary
- Tumor segmentation using U-Net
- Grad-CAM visualization for model explainability
- Prediction confidence
- Probability for each class
- Tumor area estimation
- PDF report generation
- User signup and login
- Previous analysis history
- Brain tumor volume demo using NIfTI files

## Classification Model

The classification model uses MobileNetV2 with transfer learning.

### Test Performance

- Test Accuracy: 89.1%
- Glioma Recall: 80.31%
- Meningioma Recall: 83.33%
- No Tumor Recall: 98.57%
- Pituitary Recall: 98.00%

### Confusion Matrix

```text
[[204  47   1   2]
 [  8 255  27  16]
 [  0   2 138   0]
 [  2   4   0 294]]
```

The main classification limitation is confusion between Glioma and Meningioma.

47 Glioma test images were incorrectly classified as Meningioma.

## Classification Improvement Experiments

Several approaches were tested to improve the classification performance.

These included:

- Data augmentation
- Class weighting
- MobileNetV2 fine-tuning
- Alternative preprocessing
- Binary Glioma/Meningioma specialist classifier
- Probability threshold tuning
- MRI plane-aware threshold tuning

None of these experiments produced a reliable improvement over the original classifier.

Therefore, the original MobileNetV2 model with 89.1% test accuracy was retained as the final classification model.

### Glioma/Meningioma Specialist Model

A separate binary model was trained to distinguish between Glioma and Meningioma.

Test Accuracy: 85.36%

Confusion Matrix:

```text
[[192  62]
 [ 20 286]]
```

Results:

- Correct Glioma: 192
- Glioma classified as Meningioma: 62
- Meningioma classified as Glioma: 20
- Correct Meningioma: 286

Because Glioma-to-Meningioma errors increased from 47 to 62, the specialist model was not used in the final application.

## MRI Plane Error Analysis

Classification errors were also analyzed according to MRI plane.

### Glioma Error Rates

- Axial: 7.1%
- Coronal: 29.6%
- Sagittal: 22.7%

Glioma-to-Meningioma error rates were:

- Axial: 4.7%
- Coronal: 29.6%
- Sagittal: 21.6%

The analysis showed that Glioma classification was considerably more difficult in coronal and sagittal MRI views.

### Meningioma Error Rates

- Axial: 21.2%
- Coronal: 15.1%
- Sagittal: 10.8%

Meningioma-to-Glioma confusion remained low:

- Axial: 2.9%
- Coronal: 2.3%
- Sagittal: 2.4%

This indicates that the Glioma/Meningioma confusion is mainly asymmetric.

## Segmentation Model

Tumor segmentation is performed using a U-Net model.

The segmentation model was evaluated using 860 test MRI images.

### U-Net Test Performance

- Dice Score: 0.8799
- IoU Score: 0.7855
- Precision: 0.9135
- Recall: 0.8486
- Segmentation Threshold: 0.50

Several segmentation thresholds were evaluated.

The highest measured Dice score was approximately 0.8802 at a threshold of 0.30.

However, the difference compared with the existing 0.50 threshold was negligible.

Therefore, the original segmentation threshold of 0.50 was retained.

## Grad-CAM Explainability

Grad-CAM is used to visualize the image regions that contributed to the classifier's prediction.

The Grad-CAM visualization was adjusted to improve clarity by:

- reducing excessive heatmap intensity,
- suppressing very weak activations,
- improving transparency of the overlay.

Grad-CAM should be interpreted as an explanation of the classifier's decision.

It does not represent the exact tumor boundary.

Exact tumor localization is provided by the U-Net segmentation mask.

## Technologies Used

- Python
- Flask
- TensorFlow
- MobileNetV2
- U-Net
- NumPy
- Pillow
- Matplotlib
- Nibabel
- ReportLab
- Flask-Login
- Flask-SQLAlchemy
- SQLAlchemy
- PostgreSQL
- Gunicorn

## Required Model Files

The application requires the following trained model files:

```text
best_cnn_model.keras
best_unet_model.keras
```

Both model files should be available in the main project directory or in the deployment environment.

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd BrainTumorProject
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application Locally

Run:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:7860
```

## Environment Variables

For production deployment, configure:

```text
SECRET_KEY
DATABASE_URL
```

A local SQLite database can be used during development.

Example:

```text
sqlite:///users.db
```

## Project Structure

```text
BrainTumorProject/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
├── .gitignore
├── best_cnn_model.keras
├── best_unet_model.keras
├── test_models.py
│
├── templates/
│
└── static/
    └── uploads/
        └── .gitkeep
```

## Current Model Performance Summary

### Classification

MobileNetV2

Test Accuracy: 89.1%

### Segmentation

U-Net

- Dice Score: 0.8799
- IoU: 0.7855
- Precision: 0.9135
- Recall: 0.8486

### Explainability

Grad-CAM visualization is used to show regions influencing the classification decision.

## Limitations

The main limitation of the classification model is distinguishing Glioma from Meningioma.

Error analysis showed that this problem is more noticeable in coronal and sagittal MRI views.

Future work may include:

- plane-specific classification models,
- ROI-based classification,
- larger and more diverse MRI datasets,
- advanced CNN or vision transformer architectures,
- segmentation-guided classification,
- ensemble models.

## Disclaimer

This project is intended for research and educational purposes only.

The predictions generated by this system are not intended to replace professional medical diagnosis, radiological interpretation, clinical judgment, or advice from qualified healthcare professionals.