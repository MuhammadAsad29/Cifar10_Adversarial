# CIFAR-10 Adversarial Robustness Project 🖼️🧠🔥

This project implements a complete pipeline for **training a CNN on
CIFAR-10**, evaluating **adversarial robustness (FGSM & PGD)**, applying
**adversarial training as a defense**, and exploring **explainability
methods**.

------------------------------------------------------------------------

## 📌 Features

-   **Data Augmentation & Preprocessing** for CIFAR-10 dataset
-   **Custom CNN Model** built with PyTorch
-   **Training Pipeline** with loss/accuracy tracking
-   **Adversarial Attacks**
    -   FGSM (Fast Gradient Sign Method)
    -   PGD (Projected Gradient Descent)
-   **Adversarial Training Defense** to improve robustness
-   **Explainability** using Grad-CAM & Integrated Gradients
-   **Image Prediction Utility** for testing custom images

------------------------------------------------------------------------

## ⚙️ Requirements

Install dependencies with:

``` bash
pip install torch torchvision matplotlib captum pytorch-grad-cam
```

------------------------------------------------------------------------

## 🚀 Usage

1.  **Run the Notebook**
    -   Open `CIFAR10.ipynb` in Jupyter or Google Colab
    -   Execute step by step
2.  **Training**
    -   Trains a CNN on CIFAR-10
    -   Saves model weights as `cnn_model.pth`
3.  **Adversarial Attacks**
    -   Compare **clean vs FGSM vs PGD accuracy**
    -   Evaluate robustness against perturbations
4.  **Adversarial Training**
    -   Retrain model with FGSM-based adversarial examples
    -   Compare results with clean-trained model
5.  **Explainability**
    -   Visualize model attention using **Grad-CAM** and **Integrated
        Gradients**
6.  **Custom Predictions**
    -   Test model predictions on your own images:

    ``` python
    from predict import predict_image
    img, result = predict_image(model, "path/to/image.jpg")
    ```

------------------------------------------------------------------------

## 📊 Results (Sample)

-   Clean model achieves **\~82% accuracy** on CIFAR-10
-   Under FGSM/PGD attacks, accuracy drops significantly
-   Adversarial training improves robustness but slightly reduces clean
    accuracy

------------------------------------------------------------------------

## 📂 Project Structure

    CIFAR10.ipynb     # Main notebook
    cnn_model.pth     # Saved model weights (after training)
    robust_eval.py    # Helper functions for robustness evaluation
    predict.py        # Image prediction utility

------------------------------------------------------------------------

## ✨ Future Work

-   Implement **ANN + RNN** variants alongside CNN
-   Add **text + image multimodal sentiment analysis**
-   Experiment with **ZeroGPU/HuggingFace** for resource optimization

------------------------------------------------------------------------

## 👨‍💻 Author

Developed as part of **Adversarial Robustness & Explainability Study**
on CIFAR-10 dataset using PyTorch by Muhammad Asad.
