# Data Directory

Place your dataset folder here before running the training script.

## Expected Structure

```
Brain_Cancer_testtrainsplit1/
├── train/
│   ├── <class_1>/
│   │   ├── image1.jpg
│   │   └── ...
│   ├── <class_2>/
│   │   └── ...
│   └── <class_N>/
│       └── ...
└── test/
    ├── <class_1>/
    │   └── ...
    ├── <class_2>/
    │   └── ...
    └── <class_N>/
        └── ...
```

Each subdirectory inside `train/` and `test/` represents one class label (e.g., `glioma`, `meningioma`, `no_tumor`, `pituitary`).

## Dataset Source

The dataset used in this project is the **Brain Cancer MRI Dataset** available on Kaggle:

> [https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset](https://www.kaggle.com/datasets/orvile/brain-cancer-mri-dataset)

Download the dataset, extract it, and place the resulting folder inside this `data/` directory following the structure shown above.

> **Note:** The dataset folder is excluded from version control via `.gitignore` due to its size.
