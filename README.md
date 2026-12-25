# PCB Defect Classification — CNN Sequential with Fine-Tuning

## Dataset
- Kaggle: https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset
- Download: `kagglehub.dataset_download("norbertelter/pcb-defect-dataset")`
- Original source images: 10,668; ROI after cleaning: 21,213.
- Train: 17,342 ROI; validation: 1,947; test: 1,924.
- Labels (in softmax index order): mouse_bite, spur, missing_hole, short, open_circuit, spurious_copper.
- ROI classification from YOLO annotations; **not** full-image object detection.

## Entire training and tuning pipeline (performed in this notebook)
1. Audit image counts and original sizes, crop YOLO annotations to 160x160 RGB ROI.
2. Split based on original train/validation/test; deduplicate exactly matching ROI hashes across splits.
3. Train baseline Keras Sequential CNN (Conv2D, MaxPooling2D) from scratch.
4. Build Keras Sequential with pretrained MobileNetV2 and explicit Conv2D/MaxPooling2D.
5. Train head with frozen backbone (Adam lr=0.001; up to 14 epochs).
6. Fine-tune last 35 MobileNetV2 layers with frozen BatchNorm (Adam lr=1e-05; up to 20 epochs).
7. Compare model candidates using **validation only**; test **once** after final selection.
8. Callback: EarlyStopping (restore best in RAM), ReduceLROnPlateau, TerminateOnNaN, CSVLogger.
- No reuse of PCB training checkpoint or prior .keras models; pretrained ImageNet weights are used for transfer learning.
- Augmentation applied to train dataset only; model exported without random image transforms.
- Model input: float32 RGB 160x160, 0..255; scaling is inside model.

## Model selection and metrics — this run
- Best by validation: **baseline_scratch**.
- Baseline validation accuracy: 98.15%.
- Frozen-head validation accuracy: 90.96%.
- Fine-tuning validation accuracy: 95.79%.
- Training accuracy: 98.78%.
- Validation accuracy: 98.15%.
- Testing accuracy: 98.02%.
- Required train/test >=85%: PASS.
- Bonus train/test >=95%: PASS.
- Epochs: baseline 12, head 14, fine-tune 20.

## Delivered files
- saved_model/: TensorFlow SavedModel with signature `serve`.
- tflite/model.tflite: FP32 TFLite model; tflite/label.txt: class labels.
- tfjs_model/model.json and shard(s) *.bin: TensorFlow.js GraphModel.
- notebook.ipynb: all code, methods, plots, test confusion matrix and inference proof.
- requirements.txt: package versions of Colab main environment.

## TFJS converter (separate venv)
- Python 3.11; tensorflowjs==4.22.0; ydf==0.11.0;
  protobuf==5.29.6; setuptools==80.9.0.

## Reproducing
1. Open notebook.ipynb in Google Colab, enable GPU if available.
2. Run all code cells in order (Internet needed); no old trained PCB checkpoint is read.
3. After completion open Colab Files > /content/submission and download manually.
4. Beware Colab /content is ephemeral. Do not claim cross-domain generalization from an augmented source split.
