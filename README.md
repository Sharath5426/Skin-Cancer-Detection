# Skin Cancer (Melanoma) Detection using CNN

## Project Overview

This project aims to develop a Convolutional Neural Network (CNN) model for the accurate detection of melanoma, a highly dangerous form of skin cancer. Early detection of melanoma is crucial as it accounts for a significant percentage of skin cancer-related deaths. By providing a solution that can evaluate medical images and alert dermatologists to the presence of melanoma, this project seeks to reduce the manual effort involved in diagnosis and potentially improve patient outcomes.

## Features

*   **Image Classification**: Classifies skin lesion images into different categories (e.g., melanoma, benign).
*   **CNN Model**: Utilizes a custom-built CNN architecture for robust feature extraction and classification.
*   **Data Augmentation**: Employs the Augmentor library to handle class imbalance and improve model generalization.
*   **Training and Validation**: Includes standard procedures for training, validation, and monitoring model performance.
*   **Visualization**: Provides visualizations for data distribution, sample images, and training metrics.

## Dataset

The project uses the **Skin Cancer ISIC (International Skin Imaging Collaboration)** dataset. This dataset comprises various skin lesion images categorized by their respective diagnoses. The dataset is expected to be provided as a `SkinCancerDataset.zip` file.

**Dataset Link**: [Skin Cancer Dataset](https://drive.google.com/file/d/1EDaXqDjVkB7HSu1-yuJTWrmoh7VjA9s6/view?usp=drive_link)

**Note**: As of the current state, the dataset is expected to be located at `/content/gdrive/MyDrive/SkinCancerDataset.zip` and will be unzipped into `/content/Skin cancer ISIC The International Skin Imaging Collaboration/`.

## Prerequisites

To run this notebook, you will need the following Python libraries. They are typically installed in a Google Colab environment or can be installed via `pip`:

*   `tensorflow`
*   `keras`
*   `numpy`
*   `pandas`
*   `matplotlib`
*   `pathlib`
*   `Pillow` (PIL)
*   `seaborn`
*   `Augmentor` (specifically installed within the notebook using `!pip install Augmentor`)

## Setup and Usage

1.  **Open in Google Colab**: This project is designed to be run in a Google Colab environment.
2.  **Mount Google Drive**: Execute the cell that mounts Google Drive to access your dataset. Ensure `SkinCancerDataset.zip` is located at `/content/gdrive/MyDrive/SkinCancerDataset.zip`.
    ```python
    from google.colab import drive
    drive.mount('/content/gdrive')
    ```
3.  **Unzip Dataset**: The notebook includes a cell to unzip the dataset. **Ensure the zip file path is correct**; currently, it expects `/content/gdrive/MyDrive/SkinCancerDataset.zip`.
    ```bash
    !unzip "/content/gdrive/MyDrive/SkinCancerDataset.zip" > /dev/null
    ```
    *If this step fails, please verify the zip file's location and name in your Google Drive.* 
4.  **Install Augmentor**: Run the `!pip install Augmentor` cell.
5.  **Run All Cells**: Execute all cells sequentially in the notebook.

## Model Architecture

The CNN model comprises:

*   **Rescaling Layer**: Normalizes pixel values from [0, 255] to [0, 1].
*   **Convolutional Blocks**: Three blocks, each with a `Conv2D` (ReLU activation) and `MaxPooling2D` layer, progressively extracting features.
*   **Dropout Layers**: Used for regularization to prevent overfitting.
*   **Flatten Layer**: Converts the 2D feature maps into a 1D vector.
*   **Dense Layers**: Fully connected layers for classification.
*   **Output Layer**: A `Dense` layer with `softmax` activation, the number of units equal to the number of classes, providing class probabilities.

The model is compiled using the `Adam` optimizer and `categorical_crossentropy` loss, with `accuracy` as the primary metric.

## Results

*(This section will be populated after successful model training. You can add graphs for accuracy/loss curves and final performance metrics here.)*

## Future Work

*   Experiment with more advanced CNN architectures (e.g., transfer learning with pre-trained models like ResNet, Inception).
*   Implement more sophisticated data augmentation techniques.
*   Explore different regularization methods and hyperparameter tuning.
*   Integrate interpretability techniques (e.g., Grad-CAM) to understand model decisions.
*   Evaluate the model on external, unseen datasets.

## Acknowledgements

*   The ISIC Archive for providing the skin cancer dataset.
*   The developers of TensorFlow, Keras, Matplotlib, and Augmentor for their invaluable libraries.
