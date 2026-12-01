# Model files

`yolo26n.pt` is the pretrained starting checkpoint and is stored at the project root.

After training and export, these files will be generated here:

- `best.pt`
- `best_fp32.onnx`
- `best_int8.onnx`

The original checkpoint and ONNX exports from the previous project are intentionally not included here because the old data split had image overlap between training and test. Retrain on the corrected dataset before publishing final results.
