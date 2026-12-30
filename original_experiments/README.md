# BioPhen Source Code

This repository contains the source code used for the experiments reported in the BioPhen manuscript.

## Notebooks

The final experimental notebooks are organized as follows:

1. `01_BioPhen_Augmentation_and_Selection.ipynb`
   - Main BioPhen augmentation and synthetic-image selection workflow.

2. `02_Downstream_Classification_Validation.ipynb`
   - Downstream ripeness-classification evaluation using the selected synthetic images.

3. `03_Poovan_Cross_Cultivar_Validation.ipynb`
   - Cross-cultivar validation on Poovan banana images.

4. `04_Same_Backbone_Biological_Consistency_Evaluation.ipynb`
   - Biological-consistency comparison of Random-valid, Visual-only, State-only, and BioPhen selections.

## Data

The dataset used in this study is deposited in Zenodo:

Data: available on request from the corresponding author

The dataset files are currently under restricted access and will be made publicly available upon publication of the article.

## Environment

Python and Jupyter Notebook are required.

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

## Running the Code

1. Download or obtain access to the dataset.
2. Place the dataset in the location expected by the notebooks, or update the dataset path in the configuration/path cell.
3. Install the dependencies from `requirements.txt`.
4. Run the notebooks in their documented experimental order.
5. Generated outputs and evaluation results will be written to the configured output directories.

## Notes

- Pretrained model weights are not included in this repository.
- Large intermediate files, cached features, temporary outputs, and development notebooks are not included.
- Local absolute file paths should be replaced with paths appropriate for the user's environment before execution.

## Citation

If you use this code or dataset, please cite the associated BioPhen manuscript and dataset record.
