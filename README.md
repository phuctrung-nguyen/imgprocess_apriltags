# AprilTag Recognition and Spatial Pose Estimation

An image processing project focused on recognizing the families, orientations, and spatial positions of AprilTags.

Image Processing course project: detect AprilTags (automatically identifying the tag family and ID), and estimate each tag's position and orientation relative to the camera.

## Structure

```
imgprocess/
├── configs/
│   ├── config.yaml          # camera, checkerboard, tag size, IDs in use
│   └── calib.yaml           # calibration result: K, dist, RMS
├── assets/
│   ├── codebooks/           # codebooks of 6 AprilTag families (.npz) + license
│   └── printables/          # generated A4 tag sheets for printing
├── src/
│   ├── core/                # shared modules
│   │   ├── camera.py        #   Step 1: open D435i camera / webcam, read config
│   │   ├── dictionaries.py  #   Step 3: codebooks, Hamming matching
│   │   └── pose.py          #   Step 8: PnP, pose ambiguity, filtering
│   ├── calibration/         # Step 2: camera calibration
│   │   ├── calibrate.py
│   │   └── calib_guide.py
│   ├── dataset/             # Steps 3–6: data generation
│   │   ├── make_tags.py     #   generate tags for printing
│   │   ├── capture_tags.py  #   capture real images + auto-labeling
│   │   └── synth.py         #   generate synthetic data
│   ├── detection/           # detectors
│   │   ├── detector.py      #   Step 10: classical image processing (blocks 1–6)
│   │   ├── official_detector.py  # official AprilTag library (labeling, baseline)
│   │   └── pipeline.py      #   YOLO-pose + ID decoding
│   ├── training/            # Step 7: model training
│   │   ├── train.py         #   YOLO-pose
│   │   └── id_cnn.py        #   ID-reading CNN
│   ├── evaluation/
│   │   └── evaluate.py      # Step 11: compare methods on real images
│   ├── app.py               # Step 9: real-time app (OpenCV window)
│   ├── gui.py               # desktop GUI: original / recognized streams, pose table, live charts
│   └── gui_widgets.py       # GUI look: colors, icons, custom-drawn widgets
├── data/                    # (not tracked by git)
│   ├── raw/                 #   real images: tags/, hard/, backgrounds/
│   ├── calib/               #   checkerboard images: images/, rejected/
│   ├── external/            #   COCO val2017 (backgrounds for synthetic data)
│   └── generated/           #   synth/, synth_family/, id_crops/
├── weights/                 # pretrained weights (yolo11n-pose.pt, ...)
├── runs/                    # training outputs (best.pt, curves, confusion matrices)
├── experiments/             # evaluation tables, snapshots from the app
└── requirements.txt
```

## Usage

Always run from the project root, as `python3 -m src.<folder>.<file>`:

```bash
pip install -r requirements.txt
python3 -m src.core.camera                 # Step 1: test the camera
python3 -m src.calibration.calibrate       # Step 2: calibrate
python3 -m src.dataset.make_tags           # generate tags for printing
python3 -m src.dataset.capture_tags        # capture labeled real images
python3 -m src.dataset.synth --preview     # preview synthetic data
python3 -m src.training.train              # train YOLO-pose
python3 -m src.evaluation.evaluate         # evaluate
python3 -m src.app                         # run real-time
python3 -m src.gui                         # run real-time with the GUI
```

On Linux the GUI (Qt 6) needs the `libxcb-cursor` library: `sudo apt install libxcb-cursor0`, or inside the conda env:

```bash
conda install -c conda-forge --no-deps xcb-util xcb-util-cursor xcb-util-image xcb-util-renderutil
```
