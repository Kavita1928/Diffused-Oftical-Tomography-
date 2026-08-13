
# Diffuse Optical Tomography for Tumor Detection

This repository contains the implementation of a **hybrid image reconstruction framework for Diffuse Optical Tomography (DOT)**.

The project focuses on improving tumor detection in biological tissues by combining traditional reconstruction techniques with optimization-based approaches. The implementation uses **MATLAB** to simulate light propagation inside tissue and reconstruct optical property distributions from boundary measurements.

## What's Inside

* Finite Element Method (FEM)-based modeling of photon propagation
* Least Squares image reconstruction
* Genetic Algorithm-based optimization
* Region of Interest (ROI) selection
* Alpha-trim filtering for artifact reduction
* Performance analysis using different source configurations

## Methodology

The reconstruction process follows three major stages:

1. Least Squares reconstruction for initial image estimation
2. Genetic Algorithm refinement to improve contrast and localization
3. Alpha-trim filtering to reduce noise and reconstruction artifacts

## Results

The implemented framework compares multiple reconstruction strategies and evaluates their performance using quantitative metrics such as reconstruction error, localization accuracy, and image contrast.

## Technologies

* MATLAB
* Finite Element Method (FEM)
* Genetic Algorithms
* Biomedical Image Reconstruction

## Academic Context

This project was developed as part of the **Bachelor of Technology in Electronics and Communication Engineering at the Indian Institute of Information Technology Guwahati** and investigates the application of hybrid optimization techniques in biomedical imaging.

*Feel free to explore the code, experiment with the parameters, and build upon the implementation.*
::: 
