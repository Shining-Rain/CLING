# CLING

Core implementation of *Continuous Instance-Level Contrastive Learning over Instance-Bound Graphs for Text-Based Person Search*.

![CLING architecture for text-based person search](assets/architecture.png)

The [graph module](cling/method.py) implements instance-bound graph alignment, collective candidate comparison, shared-cue suppression and confuser-aware calibration. The [model](cling/model.py) connects these components to the detector and CLIP RN50 encoders.

The [model configurations](configs/) cover CUHK-SYSU-TBPS and PRW-TBPS. The model expects annotated images with tokenized descriptions and returns losses inside an [EventStorage](psd2/utils/events.py) context. Training scripts, evaluation code and benchmark protocols are outside the scope of this release.

## Data sources

| Dataset | Scene images, boxes and person IDs | Text descriptions |
| --- | --- | --- |
| CUHK-SYSU-TBPS | [CUHK-SYSU](https://github.com/ShuangLI59/person_search#experiments) | CUHK-PEDES descriptions paired with CUHK-SYSU boxes |
| PRW-TBPS | [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html) | PRW-TBPS descriptions paired with PRW boxes |

[Text-based Person Search](https://github.com/Dacun/Text-based-Person-Search) provides the paired text annotations for both datasets.
