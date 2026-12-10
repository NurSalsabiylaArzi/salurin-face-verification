# Salurin – Face Verification for Social Assistance Distribution

## Project Overview

Salurin merupakan proyek akademik kolaboratif yang dikembangkan untuk mendukung verifikasi identitas penerima bantuan sosial menggunakan teknologi pengenalan wajah berbasis Deep Learning.

Sistem dirancang untuk membantu memastikan kesesuaian identitas penerima bantuan dan mendukung pencegahan pengambilan bantuan secara berulang.

## Project Objectives

- Mengembangkan sistem verifikasi wajah penerima bantuan sosial.
- Melakukan pengumpulan dan preprocessing data citra wajah.
- Membandingkan performa model pretrained untuk pengenalan wajah.
- Menentukan threshold verifikasi berdasarkan hasil validasi.
- Mengintegrasikan model pengenalan wajah ke dalam prototipe aplikasi Salurin.

## Model Comparison

| Model | Architecture |
|---|---|
| SFace | MobileFaceNet |
| ArcFace | ResNet-50 |
| AdaFace | IR-50 |

Ketiga model dibandingkan menggunakan data evaluasi yang sama untuk menentukan model yang paling sesuai dengan kebutuhan prototipe.

## Data Collection

Pengumpulan data dilakukan menggunakan kamera dengan persetujuan relawan melalui beberapa kondisi:

- Frontal position
- Slight right rotation
- Slight left rotation
- Low-light condition

## Methodology

1. Face Data Collection
2. Face Detection
3. Facial Landmark Detection
4. Face Alignment
5. Image Preprocessing
6. Feature Extraction
7. Face Embedding Generation
8. Model Comparison
9. Cosine Similarity Calculation
10. Genuine and Impostor Testing
11. Threshold Selection
12. Model Evaluation
13. Prototype Integration

## Selected Model

- Face Detection: YuNet
- Face Recognition: ArcFace
- CNN Architecture: ResNet-50
- Embedding Dimension: 512
- Similarity Metric: Cosine Similarity
- Verification Method: One-to-One Face Verification

ArcFace was selected based on the validation results, producing the fewest matching errors among the evaluated models.

## Face Registration

1. Capture five facial images.
2. Detect and align faces using YuNet.
3. Extract facial embeddings using ArcFace.
4. Combine embeddings into a reference embedding.
5. Store the reference associated with the recipient ID.

## Face Verification

1. Capture a new facial image.
2. Detect and align the face.
3. Extract a 512-dimensional embedding.
4. Compare the embedding with the registered reference.
5. Calculate cosine similarity.
6. Determine the verification result using the selected threshold.

## Model Evaluation

The evaluation process includes:

- Genuine Testing
- Impostor Testing
- Similarity Score Analysis
- Threshold Selection
- False Acceptance Analysis
- False Rejection Analysis
- Comparison of Pretrained Models

## System Architecture

Camera → YuNet → Face Alignment → ArcFace → Face Embedding → Cosine Similarity → Verification Result

## Technologies Used

- Python
- OpenCV
- NumPy
- Deep Learning
- Convolutional Neural Network (CNN)
- YuNet
- SFace
- ArcFace
- AdaFace
- Cosine Similarity

## Privacy and Data Protection

Facial images, biometric embeddings, recipient identities, and confidential information are not published in this repository.

Research data collection is conducted with participant consent.

## Project Limitations

This project uses pretrained models without training from scratch or fine-tuning.

The selected model is based on the available research dataset and validation conditions.

The system is an academic prototype and has not been independently validated for operational social assistance distribution.

## Academic Information

- University: Universitas Teknologi Yogyakarta
- Study Program: Data Science
- Project Type: Collaborative Academic Project
- Project Status: In Development

## Portfolio

Nur Salsabiyla Arzi

[LinkedIn](https://www.linkedin.com/in/nur-salsabiyla-arzi-600b76390/)

## Repository Status

This repository documents the data science and face verification components of the Salurin project.
