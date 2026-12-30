<h1 align="center">CLING</h1>

<p align="center">
  <strong>Continuous Instance-Level Contrastive Learning over Instance-Bound Graphs for Text-Based Person Search</strong>
</p>

<p align="center">🎉 Accepted at <strong>AAAI 2027</strong></p>

Text-based person search aims to localize and identify a target person in unconstrained scene images given a natural language description. However, multiple pedestrians within the same scene often share salient visual attributes, making it difficult to distinguish the target through global image-text similarity alone. To address this challenge, we propose **CLING**, a framework that learns discriminative instance-level representations through continuous contrastive learning over instance-bound graphs.

![CLING architecture for text-based person search](assets/architecture.png)

## Data sources

| Dataset | Scene images, boxes and person IDs | Text descriptions |
| --- | --- | --- |
| CUHK-SYSU-TBPS | [CUHK-SYSU](https://github.com/ShuangLI59/person_search#experiments) | CUHK-PEDES descriptions paired with CUHK-SYSU boxes |
| PRW-TBPS | [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html) | PRW-TBPS descriptions paired with PRW boxes |

[Text-based Person Search](https://github.com/Dacun/Text-based-Person-Search) provides the paired text annotations for both datasets.

## Training CLING

This release provides training and label-free model inference. Choose the query and gallery protocol, matching rules and evaluation metrics for your benchmark.

Install a matched PyTorch and torchvision pair with RoIAlign and NMS. The local checks used Python 3.10, PyTorch 2.5.0 and torchvision 0.20.0. Install the remaining packages with `python -m pip install -r requirements.txt`. This implementation uses the included `psd2` detection modules. Model construction looks for OpenAI CLIP `RN50.pt` in `CLING_CLIP_ROOT` or `~/.cache/clip` and downloads it if needed. Cache it before starting multiple workers.

Place the original training files under a data root such as `Data`. Keep the text JSON filenames without an extension.

```text
Data/
  PRW/
    frames/  annotations/  frame_train.mat  ID_train.mat  PRW-TBPS_train
  cuhk_sysu/
    Image/SSM/  CUHK-SYSU-TBPS_train
    annotation/Images.mat  annotation/pool.mat  annotation/test/train_test/Train.mat
```

The first command takes one AdamW step in memory and exits without saving weights. The next commands launch independent training runs. Use a fresh output directory per seed.

```bash
python train.py prw --data-root Data --check
torchrun --standalone --nproc-per-node=2 train.py prw --data-root Data --seed 42
torchrun --standalone --nproc-per-node=2 train.py cuhk --data-root Data --seed 42
```

The global batch size is 8. Both configurations use AdamW with a constant learning rate of 1e-5. PRW runs for 21,390 steps and CUHK-SYSU for 33,600 steps. The loader assigns contiguous OIM rows to known training identities and keeps unidentified people for detection and the unlabeled queue. Detection alone may initially produce no eligible target–confuser pairs.

The final checkpoint is saved as `runs/<dataset>_<seed>/model_final.pth` unless you specify an output directory with `--output`. Legacy relation weights with two extra reliability inputs are migrated with a warning. Reset the optimizer state for the resized layer before further training.

## Model inference

Pass a list of full-scene RGB tensors in CHW format with floating-point values in [0, 1]. Supply a tokenized query of shape `[77]` or a batch of queries of shape `[Q, 77]` for each image. No annotations are required.

In evaluation mode, the model pads and processes each image separately so that other images in the list cannot change its padding or detector batch size. Results follow the input order. This can reduce image throughput. You can cache gallery features and score multiple queries together. Rebuild any gallery cache created with batched image extraction.

```python
import torch
from psd2.config import get_cfg
from psd2.data.mappers import SearchMapperTextBased, read_image
from psd2.modeling import build_model

cfg = get_cfg()
cfg.merge_from_file("configs/prw.yaml")
cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = build_model(cfg)
weights = torch.load("runs/prw_42/model_final.pth", map_location="cpu", weights_only=True)
model.load_state_dict(weights.get("model", weights), strict=True)
model.eval()
mapper = SearchMapperTextBased(cfg)
image = mapper.totensor(read_image("scene.jpg", cfg.INPUT.FORMAT))
tokens = mapper.tokenize("A person in a white top, black pants, carrying a backpack.")
with torch.inference_mode():
    result = model([{"image": image, "tokens": tokens}])[0]
```

Each result contains `boxes` in input-image XYXY coordinates with shape `[Q, N, 4]` and `scores` with shape `[Q, N]`. Every query ranks all N detections of its scene by Eq. (13). The corresponding `detection_scores`, `baseline_scores`, `graph_scores` and `residual_scores` follow the same order. Empty scenes have N = 0. If you resize an image, map the returned coordinates back to its original size as needed.

For repeated queries, `model([{"image": image}])[0]` returns an unranked gallery entry. Pass that entry and encoded text to `model.rank_gallery(model.encode_queries(tokens), entry)`. The shared direction is computed separately for each query and scene. Identity matching, prototypes, GMM fitting and OIM updates run only during training.

## Implementation choices

* `cling/method.py` implements Eqs. (1)–(14). All textual roles require a lexical match. A query without a matched role has zero graph and residual scores. For such queries, calibration retains the ranking and margin terms and omits the KL term because the residual teacher is uniform. The two endpoints and relation type determine each relation response. Context is excluded from binding.
* Training skips horizontal flips for the entire image if any caption contains the word `left` or `right` (case insensitive). Other images retain the 0.5 flip probability. Captions are unchanged.
* The detector keeps all appended ground-truth boxes, even when they exceed the foreground quota. Background samples fill the remaining RoI budget before spatial jitter adds one box per ground-truth instance.
* During backward, the OIM queue accepts anonymous features (ID −1) in FIFO order. Its persistent tail points to the next write position. A full turn leaves that position unchanged.
* `cling/model.py` constructs the candidate set before detector supervision updates the RoI head. Training uses identities only after detection for CLING. Prototype comparison and Gaussian calibration supply training supervision. The four-layer cross-modal Transformer belongs to the base reconstruction objective.
* Defaults include confidence-weighted global cosine similarity, K = 1, a graph coefficient of 0.2 and a residual coefficient of 0.05. Eq. (15) uses fixed weights 1, 0.05 and 1 for CIC, residual and calibration. Set `PERSON_SEARCH.REID.CLING.LEGACY_LOSS_RAMP` to true to restore the earlier CIC and calibration schedule. These numerical choices and AdamW weight decay of 1e-4 are implementation settings where the main paper leaves details open.
