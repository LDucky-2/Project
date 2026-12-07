# Project Setup & Execution Guide

Follow the steps below to set up the environment, download the required model weights, and run the retrieval pipeline.
- Make sure to read the "main()" function from search.py
- Also run the E5_model_downloader.py to download the damn thing
- if you want to run automated queries, just make more quries dicts in the Benchmark_queries.py
---

## 1. Create a Virtual Environment & Install Dependencies

Create an isolated Python environment and install all required packages listed in `requirements.txt`.

## Windows
- python -m venv venv
- .\venv\Scripts\activate
- pip install --upgrade pip
- pip install -r requirements.txt

