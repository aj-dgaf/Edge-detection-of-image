# 🔬 Edge Detection Lab

A **Streamlit dashboard** for pure mathematical edge detection — implemented from scratch with NumPy, without any OpenCV edge-detection functions.

---

## Project Structure

```
edge_detection/
├── app.py                     # Main Streamlit dashboard
├── requirements.txt           # Python dependencies
├── edge_detection.ipynb       # Original notebook (testing phase)
└── detectors/
    ├── __init__.py
    └── core.py                # All edge-detection algorithms
```

---

## Operators Implemented

| Operator | Kernel | Description |
|---|---|---|
| **Roberts Cross** | 2×2 diagonal | Simplest, most noise-sensitive |
| **Prewitt** | 3×3 uniform | Better noise tolerance |
| **Sobel** | 3×3 weighted | Best localization of 1st-order ops |
| **LoG** | Variable (Gauss + Laplacian) | 2nd-order; zero-crossing edges |
| **Canny** | Multi-stage pipeline | Optimal detector (thin, connected edges) |

---

## Running the Dashboard

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## Customizable Parameters

### Sidebar Controls

| Section | Parameters |
|---|---|
| **Image Source** | Upload any image or use the built-in synthetic test image |
| **Operator Selection** | Toggle each operator on/off |
| **Gradient Direction** | Combined magnitude / Gx only / Gy only |
| **LoG Parameters** | Gaussian sigma (σ), Gaussian kernel size |
| **Canny Parameters** | Gaussian sigma, low threshold ratio, high threshold ratio |
| **Display** | Colormap for magnitude maps, edge density threshold |
| **Quantitative Analysis** | Toggle edge-density bar chart |

---

## Mathematical Background

All operators implement the discrete 2-D convolution:

$$G[i,j] = \sum_m \sum_n I[i-m,\, j-n] \cdot K[m,n]$$

- **1st-order operators** estimate $|G| = \sqrt{G_x^2 + G_y^2}$
- **Edge direction**: $\theta = \arctan(G_y / G_x)$
- **LoG** uses the 2nd derivative — edges appear at zero crossings
- **Canny** achieves optimality on detection, localization, and single response

---

*All implementations use NumPy only — no OpenCV edge detection functions were harmed in the making of this project.*
