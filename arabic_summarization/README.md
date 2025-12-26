# Arabic Dialect Summarization Project

## Overview
Fine-tune AraBART for summarizing dialectal Arabic texts from educational videos. Includes training, inference, and Streamlit app.

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Prepare data in `data/`.

## Usage
- Train: `python main.py --mode train`
- Infer: `python main.py --mode infer --text "Your text here"`
- Streamlit App: `streamlit run streamlit_app.py`

## Logging
Logs saved in `logs/training.log`.