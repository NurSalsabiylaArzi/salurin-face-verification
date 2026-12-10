# Salurin – Face Verification for Social Assistance Distribution

## Project Overview

Salurin merupakan proyek akademik kolaboratif yang dikembangkan untuk mendukung verifikasi identitas penerima bantuan sosial menggunakan teknologi pengenalan wajah berbasis Deep Learning.

Sistem dirancang untuk membantu memastikan kesesuaian identitas penerima bantuan dan mendukung pencegahan pengambilan bantuan secara berulang.

Proyek ini mencakup pengumpulan data, preprocessing citra wajah, perbandingan model pretrained, evaluasi performa, penentuan threshold, serta implementasi model melalui FastAPI.

## Project Objectives

- Mengembangkan sistem verifikasi wajah penerima bantuan sosial.
- Melakukan pengumpulan dan preprocessing data citra wajah.
- Membandingkan performa tiga model pretrained untuk pengenalan wajah.
- Melakukan pengujian genuine dan impostor.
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
11. Threshold Calibration
12. Model Evaluation
13. Model Selection
14. API Development
15. Prototype Integration

## Selected Model

| Component | Specification |
|---|---|
| Face Detection | YuNet |
| Face Recognition | ArcFace |
| CNN Architecture | ResNet-50 |
| Model Checkpoint | w600k_r50.onnx |
| Input Image Size | 112 × 112 pixels |
| Embedding Dimension | 512 |
| Similarity Metric | Cosine Similarity |
| Verification Method | One-to-One Face Verification |
| Final Threshold | 0.4265835 |
| Enrollment | 5 photos |
| Verification | 1 photo |
| Inference Engine | ONNX Runtime |
| Execution Provider | CPU |
| API Framework | FastAPI |
| Reference Storage | SQLite |

ArcFace was selected based on the validation results because it produced the lowest balanced error among the three evaluated models.

## Face Registration

1. Capture five facial images of the same person.
2. Detect facial landmarks using YuNet.
3. Perform face alignment and image preprocessing.
4. Extract facial embeddings using ArcFace.
5. Normalize and combine the five embeddings into a single reference embedding.
6. Store the reference embedding associated with the recipient ID.

## Face Verification

1. Capture a new facial image.
2. Detect and align the face using YuNet.
3. Extract a 512-dimensional embedding using ArcFace.
4. Compare the embedding with the registered reference.
5. Calculate cosine similarity.
6. Compare the similarity score with the final threshold.
7. Return the verification result.

## Model Evaluation

The evaluation process includes:

- Genuine Testing
- Impostor Testing
- Similarity Score Analysis
- False Acceptance Rate (FAR)
- False Rejection Rate (FRR)
- Balanced Error Rate
- Threshold Calibration
- Processing Time Analysis

### Initial Validation Results

The initial comparison used 10 enrollment photos per person and a common threshold of 0.5.

Each model was evaluated using 200 genuine comparisons and 800 impostor comparisons.

| Metric | SFace | ArcFace | AdaFace |
|---|---:|---:|---:|
| True Positive | 195 | 199 | 198 |
| False Negative | 5 | 1 | 2 |
| False Positive | 1 | 0 | 0 |
| True Negative | 799 | 800 | 800 |
| FAR | 0.125% | 0% | 0% |
| FRR | 2.5% | 0.5% | 1% |
| Balanced Error | 1.3125% | 0.25% | 0.5% |
| Mean Processing Time per Photo | 39.51 ms | 89.80 ms | 58.37 ms |

ArcFace achieved the lowest balanced error during initial validation, although its processing time was higher than SFace and AdaFace.

### Threshold Calibration

Threshold calibration was performed to determine suitable decision thresholds based on the validation dataset.

| Model | Threshold | FAR | FRR | Balanced Error |
|---|---:|---:|---:|---:|
| SFace | 0.4159885 | 1.25% | 0.5% | 0.875% |
| ArcFace | 0.4265835 | 0% | 0% | 0% |
| AdaFace | 0.3826945 | 0.125% | 0% | 0.0625% |

Based on the validation results, ArcFace was selected as the final face recognition model with a threshold of 0.4265835.

### Pilot Testing Results

Pilot testing was conducted using 10 enrollment photos per person, with 80 genuine comparisons and 320 impostor comparisons for each model.

| Metric | SFace | ArcFace | AdaFace |
|---|---:|---:|---:|
| True Positive | 80 | 80 | 80 |
| False Negative | 0 | 0 | 0 |
| False Positive | 0 | 0 | 0 |
| True Negative | 320 | 320 | 320 |
| FAR | 0% | 0% | 0% |
| FRR | 0% | 0% | 0% |

All three models correctly classified the evaluated pairs under the limited pilot testing conditions.

### Final ArcFace Configuration

The enrollment configuration was reduced from 10 photos to 5 photos per person to simplify the registration process.

The first five enrollment records were selected without score-based selection. The previously selected threshold remained unchanged.

### Five-Photo Enrollment Validation

| Evaluation Metric | Result |
|---|---:|
| Enrollment Photos per Person | 5 |
| Validation Photos | 200 |
| Total Comparisons | 1,000 |
| Genuine Comparisons | 200 |
| Impostor Comparisons | 800 |
| True Positive | 200 |
| False Negative | 0 |
| False Positive | 0 |
| True Negative | 800 |
| FAR | 0% |
| FRR | 0% |
| Threshold | 0.4265835 |

These results were obtained by re-evaluating the existing validation dataset, not through a new independent testing dataset.

## System Architecture

Camera → YuNet → Face Alignment → Image Preprocessing → ArcFace → Face Embedding → Cosine Similarity → Threshold Decision → Verification Result

## API Implementation

The selected ArcFace model was integrated into a FastAPI service to support face registration and verification.

| Method | Endpoint | Function |
|---|---|---|
| GET | /health | Service health check |
| GET | /v1/model | Model information |
| GET | /v1/people/{person_id} | Enrollment status |
| POST | /v1/people/{person_id}/enroll | Face registration |
| POST | /v1/people/{person_id}/verify | Face verification |

The API includes:

- API Key Authentication
- Image Input Validation
- Duplicate Photo Detection
- Face Detection Validation
- Embedding Version Control
- Model Integrity Verification
- SQLite Reference Storage
- Error Handling
- Synthetic Input Testing

## Technologies Used

- Python
- OpenCV
- NumPy
- Pillow
- ONNX Runtime
- FastAPI
- Uvicorn
- SQLite
- Deep Learning
- Convolutional Neural Network (CNN)
- YuNet
- SFace
- ArcFace
- AdaFace

## Repository Structure

- README.md: Project documentation
- salurin_inferensi.py: ArcFace inference and face verification engine
- salurin_face_api.py: Face registration and verification API
- requirements.txt: Python dependencies

## Privacy and Data Protection

Facial images, biometric embeddings, recipient identities, research participant data, database files, and confidential credentials are excluded from this repository.

Research data collection is conducted with participant consent.

API authentication uses an environment variable rather than a hardcoded API key.

## Project Limitations

- This project uses pretrained models without training from scratch or fine-tuning.
- Model selection is based on the available research dataset and validation conditions.
- Pilot testing involved a limited number of participants.
- Zero observed false acceptance and false rejection rates do not guarantee perfect performance on unseen data.
- The five-photo enrollment configuration was evaluated using the existing validation dataset.
- Liveness detection and anti-spoofing have not been implemented.
- Biometric reference storage requires further security improvements before operational deployment.
- The system is an academic prototype and has not been independently validated for operational social assistance distribution.

## Academic Information

- University: Universitas Teknologi Yogyakarta
- Study Program: Data Science
- Project Type: Collaborative Academic Project
- Project Status: In Development

## Portfolio

Nur Salsabiyla Arzi

[LinkedIn](https://www.linkedin.com/in/nur-salsabiyla-arzi-600b76390/)

## Repository Status

This repository documents the data science, model evaluation, and face verification components of the Salurin project.

The repository presents the ArcFace inference engine, verification API, Python dependencies, and previously recorded experimental results.

Biometric datasets, trained model weights, and operational databases are not included.
