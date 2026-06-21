# XGBoost: Decision Trees as Base Learners 

This repository explores the mechanics of using **XGBoost** (Extreme Gradient Boosting) with decision trees as base estimators for robust classification. It demonstrates how to integrate `xgboost` with `scikit-learn` for efficient, non-linear modeling.

## Project Overview
The project focuses on the core strength of XGBoost: using an ensemble of decision trees to iteratively improve classification accuracy. By default, XGBoost uses tree-based base learners, making it a highly effective tool for capturing intricate patterns in structured data.

## Key Features
* **Tree-Based Classification**: Utilizing `xgboost` for binary and multi-class classification tasks.
* **Base Learner Dynamics**: Understanding how XGBoost leverages the `gbtree` booster to aggregate weak decision tree learners into a strong predictive model.
* **Pipeline Integration**: Seamlessly incorporating XGBoost models into standard `scikit-learn` training and testing workflows.
* **Non-Linear Mapping**: Visualizing the model's ability to handle complex decision boundaries through gradient boosting.



## Tech Stack
* **Language**: Python
* **Machine Learning**: `xgboost`, `scikit-learn`
* **Data Handling**: `pandas`, `numpy`

## Setup & Installation

### 1. Environment Configuration
It is recommended to use a Conda or virtual environment:

```bash
# Create and activate the environment
git clone https://github.com/Joe-Naz01/xgboost_class.git
cd xgboost_class
jupyter notebook

conda create -n xgboost_trees python=3.10 -y
conda activate xgboost_trees

# Install dependencies
pip install -r requirements.txt