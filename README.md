# Seg-to-3D Pipeline

An end-to-end pipeline combining **image segmentation** and **3D generative AI** to reconstruct textured 3D meshes from a single 2D image.

This project explores how state-of-the-art segmentation models (SAM, SegFormer) can be integrated with 3D generative models (Zero123++, TripoSR) to form a fully automated image-to-mesh workflow, running on Google Colab with a T4 GPU.

---

## Overview

The pipeline is divided into two major parts:

### Part A — Segmentation Analysis
| Section | Description |
|---------|-------------|
| A1 | SAM (Segment Anything Model) automatic mask generation |
| A2 | Multi-view semantic segmentation with SegFormer + K-means clustering |
| A3 | Multimodal segmentation combining multiple approaches |

### Part B — 3D Generative AI
| Section | Description |
|---------|-------------|
| B1 | Zero123++ multi-view generation (12 views from 1 image) |
| B2 | Zero123++ → TripoSR → 3D mesh reconstruction |
| B3 | Automatic material replacement and UV texture mapping |

---

## Pipeline Architecture

```
Single Image
    │
    ▼
[Part A] SAM / SegFormer Segmentation
    │  Instance masks, semantic labels, part extraction
    │
    ▼
[B1] Zero123++ Multi-view Generation
    │  12 synthesized views (float16, 30 inference steps)
    │
    ▼
[B2] TripoSR 3D Reconstruction
    │  Scene codes → Marching Cubes (256³) → OBJ mesh
    │
    ▼
[B3] Automatic Material Replacement
    │  K-means material zones → Spherical UV mapping → Texture export
    │
    ▼
Textured 3D Mesh (.obj)
```

---

## Models Used

| Model | Source | Purpose |
|-------|--------|---------|
| SAM ViT-B | `facebookresearch/segment-anything` | Instance segmentation |
| SegFormer-B5 | `nvidia/segformer-b5-finetuned-ade-640-640` | Semantic segmentation |
| Zero123++ v1.1 | `sudo-ai/zero123plus-v1.1` | Multi-view image generation |
| TripoSR | `stabilityai/TripoSR` | Single-image 3D reconstruction |

---

## Requirements

- Google Colab with **T4 GPU** (or equivalent CUDA-enabled GPU)
- CUDA 11.8
- Python 3.x

Key dependencies are installed automatically in the notebook:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install segment-anything transformers diffusers
pip install einops omegaconf trimesh tqdm rembg[gpu]
pip install git+https://github.com/tatsy/torchmcubes.git
git clone https://github.com/VAST-AI-Research/TripoSR.git
```

SAM checkpoint (~375 MB):
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

---

## Usage

1. Open `seg_to_3d_pipeline.ipynb` in Google Colab
2. Set runtime to **GPU (T4)**
3. Run all cells sequentially — total processing time is approximately **10–12 minutes**
4. Outputs include:
   - Segmentation masks and visualizations
   - 12 generated multi-view images
   - 3D mesh (`.obj`) with UV texture map
   - Before/after comparison renders from multiple angles

---

## Known Limitations

- **Geometric consistency**: Zero123++ may produce inconsistent geometry across views for complex shapes
- **Mesh resolution**: 256³ voxel resolution loses fine details (stitching, logos, small hardware)
- **Reflective surfaces**: SegFormer struggles with highly reflective or transparent materials
- **Texture quality**: Spherical UV projection introduces distortion at poles

---

## Tech Stack

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?style=flat&logo=nvidia&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat&logo=googlecolab&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black)
