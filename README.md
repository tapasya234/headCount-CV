# Face Counting Challenge

[Hackathon by AnalyticsVidhya](https://www.analyticsvidhya.com/datahack/contest/vista-codefest-computer-vision-1/)

## Overview

This project addresses the **People Detection and Head Counting** task, a classical yet non-trivial problem in computer vision. Given a group photograph or selfie, the goal is to automatically estimate the **number of human heads** present in the image.

The challenge provides a labeled training dataset containing:

* Images
* Bounding-box coordinates for detected heads
* Head count per image

The objective is to build a model that predicts **head count for each image in the test set** as accurately as possible.

## Problem Statement

Modern crowd and safety analytics systems rely heavily on reliable head-counting algorithms. However, variations in scale, occlusion, perspective distortion, and group density make this a difficult task.

The task is to:

1. Use the labeled training images to develop a robust head-counting model.
2. Apply the model to the test images.
3. Generate predictions for each test image.
4. Minimize the **Root Mean Squared Error (RMSE)** between predicted and actual head counts.

## Dataset Description

The dataset consists of two primary folders:

1. Training Set

    * Images
    * Bounding-box annotations (x, y, width, height)
    * Ground-truth head count per image
1. Test Set

    * Images only (no annotations)
    * Head count must be predicted
