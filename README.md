# ENHANCED-IMPUTATION-PREDICTION

## 📋 Overview

This project implements a time series data imputation and prediction system with comparison between stacking methods and baseline models.

## 🚀 Getting Started

This project follows a two-stage execution workflow:

### **Stage 1: Imputation (Data Imputation)**

The first step is to run the imputation notebook:

```
code/imputation/imputation.ipynb
```

This notebook performs:
- Loading and preparation of original data
- Application of different imputation methods (KNNImputer, BackwardFill, ForwardFill, Mean, Median)
- Generation of imputed files in the `datasets/imputed-series/` folder

**How to run:**
1. Open the notebook `code/imputation/imputation.ipynb`
2. Execute all notebook cells
3. Wait for the data imputation to complete

### **Stage 2: Prediction Model Training**

After completing the imputation, follow the detailed instructions in:

```
prediction_stacking_vs_baseline/Prediction_Model_Trainer.md
```

This document contains:
- Instructions for training prediction models
- Comparison between stacking method and baseline models
- Examples of how to run training scripts
- Results interpretation

## 📁 Project Structure

```
├── code/
│   ├── analysis/              # Analysis scripts
│   ├── imputation/            # Imputation notebook ⭐ (Run first!)
│   └── pre-process-series/    # Pre-processing
├── datasets/
│   ├── originals/             # Original data
│   └── imputed-series/        # Data after imputation (generated in Stage 1)
├── prediction_stacking_vs_baseline/
│   ├── Prediction_Model_Trainer.md  # ⭐ Execution instructions (Stage 2)
│   ├── trainer_model/               # Training scripts
│   └── graphics_comparison/         # Visualizations
└── results/                   # Final results
```

## ✅ Execution Checklist

- [ ] 1. Run the notebook: `code/imputation/imputation.ipynb`
- [ ] 2. Verify data was generated in `datasets/imputed-series/`
- [ ] 3. Read and follow instructions in `prediction_stacking_vs_baseline/Prediction_Model_Trainer.md`
- [ ] 4. Execute training scripts according to instructions
- [ ] 5. Analyze results in `results/`

## 📖 More Information

For technical details about model training and results comparison, see:
- [Prediction Model Trainer Documentation](prediction_stacking_vs_baseline/Prediction_Model_Trainer.md)

## 📝 Requirements

Check the `requirements.txt` file for all required dependencies.