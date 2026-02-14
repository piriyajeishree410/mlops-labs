# MLOps Lab – Dockerized ML Training & Evaluation

## Project Overview

This project demonstrates a containerized Machine Learning workflow using Docker.
The pipeline trains and evaluates a classification model on the **Wine dataset** from scikit-learn.

The implementation includes:

* Model training
* Model persistence
* Model evaluation
* Docker containerization
* Automation using Makefile
* Execution on a GCP Ubuntu VM

This project follows MLOps best practices by separating training and evaluation logic and ensuring reproducibility via Docker.

---

## Dataset

We use the **Wine Dataset** from `sklearn.datasets`.

* Multi-class classification problem
* 3 target classes
* 13 numerical features
* Small structured dataset suitable for demonstration

---

## Model Used

* **RandomForestClassifier**
* 200 estimators
* Random state fixed for reproducibility

---

## Project Structure

```
mlops-labs/
│
├── src/
│   ├── train.py        # Trains model and saves it
│   ├── evaluate.py     # Loads saved model and evaluates performance
│
├── models/             # Stores trained model (generated at runtime)
│
├── Dockerfile          # Container configuration
├── Makefile            # Automation commands
├── requirements.txt    # Python dependencies
├── README.md
└── .gitignore
```

---

## Environment Setup

This project was executed and tested on:

* **Google Cloud Platform (GCP) VM**
* Ubuntu 22.04 LTS
* Docker Engine
* GNU Make

---

## 🐳 Docker Setup

### 1️. Build Docker Image

```
make build
```

This builds the Docker image using the Dockerfile.

---

### 2. Train the Model

```
make train
```

This will:

* Train the RandomForest model
* Print accuracy and classification report
* Save the model inside `models/` directory

Example Output:

```
Model Accuracy: 1.0000
Classification Report:
...
Model saved successfully!
```

---

### 3. Evaluate the Model

```
make evaluate
```

This will:

* Load saved model from `models/`
* Run evaluation
* Print:

  * Accuracy
  * Confusion Matrix
  * Classification Report

Example Output:

```
Evaluation Accuracy: 1.0000

Confusion Matrix:
[[14  0  0]
 [ 0 14  0]
 [ 0  0  8]]
```

---

## Dockerfile Explanation

The Dockerfile:

* Uses Python 3.10 slim image
* Installs required dependencies
* Copies source code
* Runs training script by default

This ensures reproducibility across environments.

---

## Makefile Commands

| Command         | Description                   |
| --------------- | ----------------------------- |
| `make build`    | Builds Docker image           |
| `make train`    | Trains model inside container |
| `make evaluate` | Evaluates saved model         |

---

## Key MLOps Concepts Demonstrated

* Containerized ML workflow
* Separation of training & evaluation
* Model persistence
* Volume mounting in Docker
* Infrastructure-independent execution
* Cloud-based development (GCP)

---

## Notes

* The trained model file is not committed to GitHub.
* The `models/` directory is excluded via `.gitignore`.
* All results are generated dynamically using Docker containers.

---

## Conclusion

This lab demonstrates how to:

* Build reproducible ML pipelines
* Containerize ML workflows
* Execute training and evaluation in isolated environments
* Use automation for repeatable execution

The project provides a simple but realistic introduction to MLOps practices.

---
