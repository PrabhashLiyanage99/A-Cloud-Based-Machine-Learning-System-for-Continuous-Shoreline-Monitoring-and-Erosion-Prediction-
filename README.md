# A-Cloud-Based-Machine-Learning-System-for-Continuous-Shoreline-Monitoring-and-Erosion-Prediction

# Physics-Informed LSTM for Shoreline Change Prediction

An integrated AI-powered shoreline monitoring and coastal erosion prediction system using satellite imagery, remote sensing, image processing, machine learning, and deep learning.

## 🌊 Project Overview

Coastal erosion is a major environmental challenge that affects coastal communities, ecosystems, and infrastructure. Traditional shoreline monitoring methods often lack the frequency, accuracy, and continuity required for effective coastal management.

This research project introduces an integrated shoreline monitoring and prediction system focused on **Calido Beach, Sri Lanka**. The system combines multi-source satellite imagery, advanced image processing techniques, machine learning, and Physics-Informed Long Short-Term Memory (LSTM) networks to monitor historical shoreline changes and forecast future shoreline positions.

The proposed solution consists of three interconnected modules designed to provide high-resolution shoreline extraction, all-weather shoreline monitoring, and future shoreline predictions.

## 🎯 Research Objectives

- Develop an automated shoreline extraction system using satellite imagery.
- Enhance low-resolution Sentinel-2 satellite images using deep learning-based super-resolution techniques.
- Monitor shoreline changes during monsoon seasons using Sentinel-1 SAR imagery.
- Apply machine learning techniques to distinguish land and water regions.
- Develop a Physics-Informed LSTM model to forecast future shoreline positions.
- Provide visualizations and insights to support coastal management and environmental decision-making.

## 🏗️ System Architecture

The research system consists of three major modules:

### Module 01 – Sentinel-2 Image Enhancement and Shoreline Extraction

- Enhance low-resolution Sentinel-2 satellite imagery using Bicubic Interpolation, EDSR, and SRGAN.
- Apply an adaptive fusion approach to combine enhanced images.
- Perform HSV-based image segmentation to identify shoreline boundaries.
- Apply morphological operations and skeletonization for shoreline extraction.

### Module 02 – Sentinel-1 SAR-Based Shoreline Monitoring

- Process Sentinel-1 Synthetic Aperture Radar (SAR) imagery for all-weather shoreline monitoring.
- Extract texture features using Gray-Level Co-occurrence Matrix (GLCM).
- Implement an adaptive-window GLCM approach to capture local shoreline characteristics.
- Apply a Random Forest Classifier to distinguish land and water regions.
- Use morphological processing and connected-component analysis to refine shoreline boundaries.

### Module 03 – Physics-Informed LSTM Shoreline Prediction

This module focuses on predicting future shoreline positions using historical shoreline observations and environmental data.

Key activities include:

- Preprocessing historical shoreline and environmental datasets.
- Performing feature engineering and temporal sequence generation.
- Developing a Physics-Informed Long Short-Term Memory (LSTM) deep learning model.
- Integrating physical relationships into the prediction framework.
- Training, optimizing, and evaluating predictive models.
- Analysing shoreline movement and forecasting future coastal erosion patterns.
- Developing interactive visualizations to explore historical and predicted shoreline changes.

## 👨‍💻 My Contributions

My primary contribution focused on the third module: **Physics-Informed LSTM-Based Shoreline Prediction**.

- Designed and implemented deep learning models for shoreline position forecasting.
- Performed data preprocessing, feature engineering, and time-series sequence generation.
- Developed and experimented with LSTM-based prediction architectures.
- Integrated physics-informed concepts into the prediction framework.
- Conducted model training, optimization, and performance evaluation.
- Analysed prediction performance using evaluation metrics such as R² and Mean Absolute Error (MAE).
- Contributed to developing an interactive Streamlit dashboard for visualizing shoreline observations and predictions.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, LSTM |
| Data Processing | Pandas, NumPy |
| Image Processing | OpenCV, HSV Segmentation |
| Satellite Data | Sentinel-1, Sentinel-2 |
| Remote Sensing | Google Earth Engine |
| Development Environment | Google Colab, Jupyter Notebook |
| Visualization | Streamlit, Matplotlib |
| Version Control | Git, GitHub |

## 📊 Research Scope and Evaluation

The predictive model was investigated using shoreline datasets from two coastal locations:

- **Calido Beach, Sri Lanka** – Primary research location.
- **Matagorda, Texas, USA** – Additional dataset for model evaluation.

Model performance was analysed using statistical evaluation metrics, including:

- Coefficient of Determination (R²)
- Mean Absolute Error (MAE)
- Comparative evaluation against baseline prediction approaches.

## 🌍 Expected Outcomes

- High-resolution shoreline boundary maps.
- Automated shoreline extraction from satellite imagery.
- Continuous shoreline monitoring during different weather conditions.
- Future shoreline position predictions.
- Improved insights into coastal erosion patterns.
- Data-driven decision support for coastal management and planning.

## 🎓 Academic Information

**Project Type:** Final Year Undergraduate Research Project  
**Degree:** B.Sc. (Hons) in Information Technology  
**Institution:** University of Moratuwa, Sri Lanka  
**Research Domain:** Machine Learning, Deep Learning, Remote Sensing, Computer Vision, and Environmental Monitoring.

## 👥 Research Team

This project was conducted collaboratively as an undergraduate research project at the University of Moratuwa.

## 📄 License

This repository is intended for academic and research purposes. Please contact the project contributors before reusing research materials or implementations.
