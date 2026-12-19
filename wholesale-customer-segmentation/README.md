# Wholesale Customer Segmentation

## Business Problem

Wholesale businesses serve customers with heterogeneous purchasing patterns. Understanding these patterns can support targeted marketing, customer retention and product recommendations.

## Project Objective

Develop a reproducible customer segmentation pipeline using unsupervised machine learning and identify meaningful customer groups through tracked and evaluated experiments.

## Technical Approach

- Dataset: UCI Wholesale Customers
- Algorithms: K-Means and Gaussian Mixture
- Framework: Scikit-learn
- Experiment tracking: MLflow
- Model packaging: MLflow Scikit-learn flavor
- Version control: Git

## Architecture

- Local MLflow Tracking Server
- SQLite backend store
- Local artifact store

## Success Criteria

- Reproducible data preparation and training
- Traceable and comparable model experiments
- Meaningful and interpretable customer segments
- Packaged model capable of assigning new customers to segments
