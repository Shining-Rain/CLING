CLING

From the repository root, place the images and annotations under `Data/cuhk_sysu/` or `Data/PRW/`. Keep the original directory structure. Place the two downloaded text files in the dataset folder as `CUHK-SYSU-TBPS_train` and `CUHK-SYSU-TBPS_test`, or `PRW-TBPS_train` and `PRW-TBPS_test`.

Train on CUHK-SYSU-TBPS with two GPUs. The first run downloads the public OpenAI CLIP RN50 initialization to `weights/RN50.pt`.

```bash
export PYTHONHASHSEED=0
python train.py --num-gpus 2 --config-file configs/cuhk.yaml SEED 42 OUTPUT_DIR runs/cuhk
```

Evaluate the checkpoint produced by training.

```bash
python train.py --num-gpus 1 --eval-only --config-file configs/cuhk.yaml MODEL.WEIGHTS runs/cuhk/model_final.pth SEED 42 OUTPUT_DIR runs/cuhk_eval
```

For PRW-TBPS, use `configs/prw.yaml` and replace `runs/cuhk` with `runs/prw` in both commands.
