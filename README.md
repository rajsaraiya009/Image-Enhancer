# Jewelry Image Enhancer ✦

A premium, high-performance local web application designed for enhancing jewelry product photos. It automates background whitening to 100% pure white, preserves authentic gold and diamond colors, filters out dust/spots, and provides an interactive "Back View" zoom inset composite tool.

---

## Key Features

1. **Automated Background Whitening**:
   - Utilizes Otsu's bimodal luminance thresholding on the L-channel (LAB space) to segment jewelry and shadows dynamically.
   - Smoothly maps highlights to transition borders into a clean, pure white (#FFFFFF) background.
2. **Dust & Border Line Filtering**:
   - Automatically detects and filters out dust particles and table border artifacts using connected component analysis and morphological closure.
3. **Interactive "Back View" Inset**:
   - Allows users to drag and resize a bounding box over any detail of the jewelry (e.g., clasp, backing, hallmark).
   - The selected region is cropped, enhanced separately (with 2x high-detail Lanczos zoom), and composited into the bottom-right corner of the final image under the label `"BACK VIEW :"`.
4. **Optimized Super-Resolution (1x, 2x, 4x)**:
   - Supports **Lanczos4** (instant 2x), AI Model **FSRCNN** (detailed 2x), and AI Model **EDSR** (ultra-res 4x).
   - *Performance Optimization*: Runs mask segmentation and morphological operations at 1x scale before resizing the soft feather mask to the upscaled size, preventing memory thrashing.
5. **100% Local & Private**:
   - Operates entirely offline with zero external cloud API dependencies.

---

## Project Structure

```
opencv/
├── app.py                     # Flask web server & endpoint controllers
├── enhance.py                 # Core OpenCV image processing pipeline
├── .gitignore                 # Files excluded from Git version control
├── README.md                  # Project documentation (this file)
├── templates/
│   └── index.html             # Premium dark-theme web UI with draggable crop box
├── uploads/                   # Folder for storing uploads (created dynamically)
├── FSRCNN_x2.pb               # AI model for 2x super-resolution
└── EDSR_x4.pb                 # AI model for 4x super-resolution
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- Anaconda / Miniconda (recommended)

### Steps
1. **Navigate to the Project Directory**:
   ```bash
   cd /Users/rajsaraiya/Projects/opencv
   ```

2. **Activate the Environment**:
   If using the designated virtual environment:
   ```bash
   source /opt/miniconda3/envs/venv/bin/activate
   ```

3. **Install Dependencies**:
   Ensure OpenCV, Flask, and NumPy are installed:
   ```bash
   pip install opencv-contrib-python flask numpy
   ```

4. **Run the Application**:
   ```bash
   python app.py
   ```

5. **Open in Browser**:
   Navigate to [http://127.0.0.1:5001](http://127.0.0.1:5001) in your browser.

---

## How to Use
1. **Upload**: Drag & drop or browse to upload a jewelry image.
2. **Adjust Slider**: Adjust the **Gold Saturation Filter** slider (default `14`) to adjust the threshold for gold detection.
3. **Select Upscale Method**: Choose between 1x, 2x (Lanczos/FSRCNN), or 4x (EDSR).
4. **Back View (Optional)**: Check **"Include Back View Inset"**, drag and resize the red crop box over the detail you want to showcase.
5. **Enhance**: Click **"Enhance Jewelry"** and download the final composite image.
