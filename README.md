<h1 align="center">CLING</h1>

<p align="center">
  <strong>Continuous Instance-Level Contrastive Learning</strong><br>
  over Instance-Bound Graphs for Text-Based Person Search
</p>

<p align="center">
  <img src="assets/architecture.png" alt="Overview of the CLING framework." width="100%">
</p>

---

![AAAI 2027](https://img.shields.io/badge/AAAI-2027-4267B2?style=flat-square)

**CLING** finds a person in a full scene image from a text description. It binds visual cues to individual pedestrians and compares people in the same image to distinguish the target from others who share similar clothing or attributes.

## Install

Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your CUDA version. We used Python 3.10, PyTorch 2.8.0 and torchvision 0.23.0. Then install the remaining dependencies.

```bash
python -m pip install numpy scipy scikit-learn pillow opencv-python-headless fvcore iopath yacs omegaconf hydra-core cloudpickle ftfy regex tensorboard tqdm termcolor tabulate pyyaml filelock
```

## Datasets

Download the original images and annotations, then add the corresponding text descriptions.

| Dataset | Images and annotations | Text descriptions | Local folder |
| --- | --- | --- | --- |
| CUHK-SYSU-TBPS | [CUHK-SYSU](https://github.com/ShuangLI59/person_search) | [Train](https://drive.google.com/file/d/1asgZ2DGtgN_7tl2SSjF8NySPXRwKQfjA/view) / [Test](https://drive.google.com/file/d/17NwIcHqmp0HhY7FmN0ciUYPvqDT6hLrP/view) | `Data/cuhk_sysu/` |
| PRW-TBPS | [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html) | [Train](https://drive.google.com/file/d/1Oh3nOWQfG4UkAJsILNeW3uZV1Mggwip7/view) / [Test](https://drive.google.com/file/d/1iyxa_BqXFsNSxTbHpczdypB0shNKp86c/view) | `Data/PRW/` |

We thank the [dataset authors](https://github.com/Dacun/Text-based-Person-Search) for providing the text annotations. See [USAGE.md](USAGE.md) for training and evaluation.
