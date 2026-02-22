# Satellite Image Super Resolution Project

## 📌 Overview

This project provides a comparative analysis of AI-based Super Resolution (SR) models specifically designed for satellite images. The application implements and evaluates four state-of-the-art deep learning models:

- **SRCNN** (Super-Resolution Convolutional Neural Network)
- **EDSR** (Enhanced Deep Super-Resolution)
- **SRGAN** (Super-Resolution Generative Adversarial Network)
- **RCAN** (Residual Channel Attention Network)

## 📊 Dataset

The project uses the **DOTA (Dataset for Object detection in Aerial Images)** dataset, which is available on Kaggle:

🔗 **Dataset URL**: https://www.kaggle.com/datasets/chandlertimm/dota-data?resource=download

### Dataset Preparation

The `Dataset.py` script processes the raw DOTA images:
1. Creates High-Resolution (HR) and Low-Resolution (LR) image pairs
2. Uses a scale factor of 4 for downsampling
3. Organizes data into train/val/test splits

To prepare the dataset:
1. Download the dataset from the Kaggle link above
2. Extract it to the project directory
3. Run the Dataset.py script to generate HR/LR pairs

## 🏗️ Project Structure

```
├── app.py                      # Streamlit application
├── Dataset.py                  # Dataset preparation script
├── architectures.py            # Model architectures
├── Metrics_comp.py             # Metrics computation
├── optimized_metrics.py        # Optimized metrics utilities
├── plot.py                     # Plotting utilities
├── test_count.py               # Test counting utilities
│
├── Evaluation_Single_Image/    # Single image evaluation scripts
│   ├── allmodels.py
│   ├── EDSR_Comparison.py
│   ├── RCAN_Comparison.py
│   ├── SRCNN_Comparison.py
│   └── SRGAN_Comparison.py
│
├── models/                     # Pre-trained model weights
│   ├── srcnn_model.pth
│   ├── edsr_model.pth
│   ├── rcan_model.pth
│   └── srgan_model.pth
│
├── Training/                   # Training scripts
│   ├── srcnn_train.py
│   ├── edsr_train.py
│   ├── rcan_train.py
│   └── srgan_train.py
│
├── Testing/                    # Testing scripts
│   ├── srcnn_test.py
│   ├── edsr_test.py
│   ├── rcan_test.py
│   └── srgan_test.py
│
└── utils/                      # Utility functions
    ├── inference.py
    ├── metrics.py
    ├── models.py
    └── visualization.py
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- PyTorch
- Streamlit
- OpenCV
- PIL (Pillow)
- NumPy
- Matplotlib

### Installation

1. Clone the repository:
```
bash
git clone <repository-url>
cd <repository-name>
```

2. Install required packages:
```
bash
pip install -r requirements.txt
```

3. Download the pre-trained models (if not included) and place them in the `models/` directory.

## 📁 Output Folder

**Important**: Before running the application, you must create an `Output` folder in the project directory. The application will save all generated super-resolved images and evaluation results to this folder.

```bash
mkdir Output
```

Or the application will automatically create this folder when generating outputs.

## 🎯 Usage

### Running the Web Application

Launch the Streamlit app:

```
bash
streamlit run app.py
```

The application provides:
- Image upload interface
- Model selection (choose from SRCNN, EDSR, SRGAN, RCAN)
- Super-resolution image generation
- Comparative evaluation metrics (PSNR, SSIM, MOS)
- Visual comparison of results

### Training Models

To train any of the models, run the corresponding training script:

```
bash
python Training/srcnn_train.py
python Training/edsr_train.py
python Training/rcan_train.py
python Training/srgan_train.py
```

### Testing Models

To test pre-trained models:

```
bash
python Testing/srcnn_test.py
python Testing/edsr_test.py
python Testing/rcan_test.py
python Testing/srgan_test.py
```

## 📈 Evaluation Metrics

The project evaluates models using:

- **PSNR** (Peak Signal-to-Noise Ratio): Measures image quality based on pixel differences
- **SSIM** (Structural Similarity Index): Measures perceived quality based on structural information
- **MOS** (Mean Opinion Score): Human-rated quality assessment

## 🤖 Models

### SRCNN
A classic deep learning approach for image super-resolution using convolutional neural networks.

### EDSR
Enhanced Deep Super-Resolution network that removes unnecessary modules from ResNet for better performance.

### SRGAN
Generative Adversarial Network approach that produces photorealistic super-resolved images.

### RCAN
Residual Channel Attention Network that uses channel attention mechanisms for feature enhancement.

## 📊 Results

The models were evaluated on satellite images from the DOTA dataset. The following results were obtained:

| Model   | PSNR      | SSIM     | MOS      |
|---------|-----------|----------|----------|
| SRCNN   | 34.12     | 0.980    | 4.90     |
| EDSR    | 38.24     | 0.992    | 4.96     |
| SRGAN   | 35.25     | 0.985    | 4.93     |
| RCAN    | 39.60     | 0.994    | 4.97     |

### Key Findings

- **RCAN** achieved the highest performance across all metrics (PSNR: 39.60, SSIM: 0.994, MOS: 4.97)
- **EDSR** performed as the second-best model with strong results (PSNR: 38.24, SSIM: 0.992)
- **SRGAN** produced visually pleasing results with good perceptual quality
- **SRCNN** showed decent performance but lagged behind the more advanced architectures

## 🔬 Future Work

Potential improvements and extensions for this project:

1. **Model Improvements**
   - Implement newer architectures like SwinIR, HAT (HR Former), or EDT
   - Add attention mechanisms for better feature extraction
   - Explore real-world super-resolution challenges (noise, blur)

2. **Training Enhancements**
   - Use larger satellite image datasets for training
   - Implement self-supervised learning approaches
   - Add data augmentation strategies specific to aerial imagery

3. **Application Features**
   - Batch processing for multiple images
   - Video super-resolution for satellite footage
   - Integration with GIS systems
   - Cloud deployment for remote sensing applications

4. **Evaluation**
   - Add more perceptual metrics (LPIPS, FID)
   - Human subjective evaluation studies
   - Cross-dataset generalization testing

5. **Edge Cases**
   - Handle various weather conditions (cloud cover, rain)
   - Process different satellite image resolutions
   - Support for multi-spectral image super-resolution

## 📝 License

This project is for research and educational purposes.

## Acknowledgments

- DOTA dataset providers
- PyTorch
- Streamlit


