# [ECCV'26] MaterialFlow: Attribute-Disentangled Material Transfer via Trajectory-Aware Velocity Modulation

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="MaterialFlow Teaser"/>
</p>

---

## Installation

```bash
git clone https://github.com/Sung-Lin/MaterialFlow.git
cd MaterialFlow
pip install -r requirements.txt
```

> **Requirements:** CUDA 12.6, Python 3.10+. The pipeline uses `FLUX.1-dev` from [black-forest-labs](https://huggingface.co/black-forest-labs/FLUX.1-dev) — accept the model license on Hugging Face before use.

---

## Usage

```bash
python -m pipeline.src.edit \
  --obj_image /path/to/object.jpg \
  --mat_image /path/to/material.jpg \
  --obj_src_prompt "<source prompt for the object>" \
  --obj_tar_prompt "<target prompt for the object with new material>" \
  --mat_src_prompt "<prompt for the material image>" \
  --config configs/config.yaml \
  --output output.png
```

### Example

```bash
python -m pipeline.src.edit \
  --obj_image assets/obj_1_512.png \
  --mat_image assets/mat_24_512.png \
  --obj_src_prompt "a white ceramic vase" \
  --obj_tar_prompt "a vase with wooden texture" \
  --mat_src_prompt "a piece of wood" \
  --config configs/config.yaml \
  --output output.png
```

### Configuration

Edit `configs/config.yaml` to adjust transfer parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `alpha` | `0.5` | Color (low-frequency) transfer strength |
| `beta` | `1.0` | Texture (full-material) transfer strength |
| `T_steps` | `28` | Total flow-matching steps |
| `n_min` | `12` | Steps reserved for final refinement |
| `n_max` | `18` | Steps used for velocity modulation |

**Tips:**
- To emphasize **color transfer**, increase `alpha` (e.g., `0.75`).
- To emphasize **texture transfer**, increase `beta` (e.g., `1.3`).
- Setting `alpha=0` isolates texture-only transfer; setting `beta=0` isolates color-only transfer.

---

## Acknowledgements

We thank the authors of FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models for their open-source code, which inspired the flow-based editing framework of this work.

We also thank the authors of MaTe: Images Are All You Need for Material Transfer via Diffusion Transformer for releasing the MTB dataset used in our evaluation.

---

## Citation

```bibtex
@inproceedings{materialflow2026,
  title     = {MaterialFlow: Attribute-Disentangled Material Transfer via Trajectory-Aware Velocity Modulation},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```
