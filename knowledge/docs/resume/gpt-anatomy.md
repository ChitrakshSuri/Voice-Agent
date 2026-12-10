---
title: GPT Anatomy
kind: project
source: resume: Chitraksh Suri Resume.pdf
---
# GPT Anatomy: Transformer from Scratch with 3D Visualizer

GPT Anatomy is a personal project dated October 2026 on the resume. It uses PyTorch, FastAPI, SSE streaming, Three.js, Docker, pytest and Render. The live demo is at https://gpt-anatomy.onrender.com and the code is at https://github.com/ChitrakshSuri/My-GPT.

## The model

Chitraksh built a 10.8M-parameter GPT-style language model from scratch in PyTorch, with 6 layers and 6 attention heads. It was trained in 50 minutes on a free Colab T4 GPU.

## The backend

A FastAPI backend uses forward hooks to capture the model's internal values and streams tokens over SSE.

## The 3D visualizer

He designed a 3D visualizer in Three.js that shows real attention, feed-forward and softmax values, with play and pause stepping through each next-token prediction.

## Deployment and performance

The project is Dockerized. Thread tuning gave 8 times faster generation on a throttled CPU.
