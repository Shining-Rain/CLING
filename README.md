<h1 align="center">CLING</h1>

<p align="center">
  <strong>Continuous Instance-Level Contrastive Learning<br>
  over Instance-Bound Graphs for Text-Based Person Search</strong>
</p>

![Congratulations! CLING has been accepted at AAAI 2027.](assets/aaai-2027.svg)

Text-based person search aims to localize and identify a target person in unconstrained scene images given a natural language description. However, multiple pedestrians within the same scene often share salient visual attributes, making it difficult to distinguish the target through global image-text similarity alone. To address this challenge, we propose **CLING**, a framework that learns discriminative instance-level representations through continuous contrastive learning over instance-bound graphs.

![CLING architecture for text-based person search](assets/architecture.png)

## Data sources

| Dataset | Scene images, boxes and person IDs | Text descriptions |
| --- | --- | --- |
| CUHK-SYSU-TBPS | [CUHK-SYSU](https://github.com/ShuangLI59/person_search#experiments) | CUHK-PEDES descriptions paired with CUHK-SYSU boxes |
| PRW-TBPS | [PRW](https://zheng-lab-anu.github.io/Project/project_prw.html) | PRW-TBPS descriptions paired with PRW boxes |

[Text-based Person Search](https://github.com/Dacun/Text-based-Person-Search) provides the paired text annotations for both datasets.
