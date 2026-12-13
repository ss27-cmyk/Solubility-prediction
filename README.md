Machine Learning-Based Aqueous Solubility Prediction

A cheminformatics and machine-learning project for predicting the aqueous solubility of organic molecules from their molecular structures.

Project Overview

Aqueous solubility is an important physicochemical property in pharmaceutical research and molecular screening. This project uses a Random Forest regression model to estimate molecular solubility (logS) from SMILES representations.

The model is trained using the ESOL/Delaney dataset containing 1,128 molecules.

Technologies Used

Python

RDKit – Molecular structure processing and feature generation

Scikit-learn – Machine learning and model evaluation

Pandas and NumPy – Data processing

SHAP – Model interpretability

Matplotlib – Data visualisation

Streamlit – Interactive web application

Joblib – Model persistence

Methodology

1. Molecular Feature Generation

RDKit is used to calculate eight molecular descriptors:

Molecular weight

LogP

Topological Polar Surface Area (TPSA)

Hydrogen bond donors and acceptors

Rotatable bonds

Aromatic rings

Aromatic proportion

Additionally, 2,048-bit Morgan fingerprints (radius 2) are generated to represent molecular structural patterns.

2. Model Development

The following approaches are compared:

Ridge Regression

Random Forest using molecular descriptors

Random Forest using molecular fingerprints

Random Forest combining descriptors and fingerprints

Randomized hyperparameter search is used to optimise the Random Forest model.

3. Model Validation

Scaffold-based splitting and nested scaffold cross-validation are implemented to evaluate generalisation across different molecular scaffolds.

4. Model Interpretability

Feature importance and SHAP analysis are used to investigate how molecular descriptors and structural fingerprints influence predicted solubility.

5. Prediction and Application

The project provides:

SMILES-based command-line prediction.

An interactive Streamlit interface.

Molecular structure visualisation.

Predicted solubility in logS, mol/L and mg/mL.

A nearest-training-molecule similarity check using Tanimoto similarity.

A low-similarity warning for molecules outside the chosen applicability-domain threshold.

Model Performance

Held-out scaffold test set:

Metric

Result

R²

0.801

RMSE

0.910

MAE

0.693

Nested scaffold cross-validation:

Metric

Mean ± Standard Deviation

R²

0.81 ± 0.05

RMSE

0.83 ± 0.07

Repository Structure

solubility.py – Molecular descriptors, fingerprints and shared prediction functions.

train.py – Model training, tuning, validation and explainability.

predict.py – Command-line prediction.

app.py – Streamlit application.

model.joblib – Saved trained model.

requirements.txt – Python dependencies.

Installation

Clone the repository:

git clone https://github.com/YOUR_USERNAME/aqueous-solubility-predictor.git
cd aqueous-solubility-predictor

Install dependencies:

pip install -r requirements.txt

Usage

Train the model

python train.py

Predict molecular solubility

python predict.py "CCO"

Launch the web application

streamlit run app.py

The dataset is downloaded automatically from the DeepChem GitHub repository when required.

Limitations

The model is trained on a relatively small dataset of 1,128 molecules.

Predictions may be unreliable for molecules structurally dissimilar to the training data.

Tree-to-tree prediction spread is a rough uncertainty indicator, not a calibrated confidence interval.

The model has not been independently validated on real-world drug candidates.

Predicted solubility should not replace experimental measurements.

This project is intended for educational and computational screening purposes, not clinical or pharmaceutical decision-making.

References

Delaney, J. S. (2004). ESOL: Estimating aqueous solubility directly from molecular structure. Journal of Chemical Information and Computer Sciences, 44(3), 1000–1005.

Wu, Z. et al. (2018). MoleculeNet: A benchmark for molecular machine learning. Chemical Science, 9, 513–530.

Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.

RDKit: Open-source cheminformatics.

