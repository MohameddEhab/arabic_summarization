import os
import logging
from typing import Tuple
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from tqdm import tqdm
import pandas as pd
from src.utils import load_config

def load_and_preprocess_data(config: dict, tokenizer: AutoTokenizer) -> Tuple[Dataset, Dataset]:
    """
    Load and preprocess the dataset for training.
    
    Args:
        config (dict): Configuration dictionary.
        tokenizer (AutoTokenizer): Pretrained tokenizer.
    
    Returns:
        Tuple[Dataset, Dataset]: Train and validation datasets.
    """
    logging.info("Starting data loading and preprocessing.")

    data_path = config['data']['dataset_path']
    df = pd.read_json(data_path, encoding='utf-8')
    logging.info(f"Loaded dataset from {data_path} with {len(df)} examples.")

    # Split data
    train_df, val_df = train_test_split(df, train_size=config['data']['train_split'], random_state=42)
    logging.info(f"Split data: Train={len(train_df)}, Val={len(val_df)}")
    
    # Convert to Hugging Face Dataset
    train_dataset = Dataset.from_pandas(train_df[["source_text", "summary_ar"]].rename(columns={"source_text": "text", "summary_ar": "summary"}))
    val_dataset = Dataset.from_pandas(val_df[["source_text", "summary_ar"]].rename(columns={"source_text": "text", "summary_ar": "summary"}))
    
    # Preprocess function
    def preprocess(examples):
        inputs = examples["text"]
        targets = examples["summary"]
        model_inputs = tokenizer(inputs, max_length=config['data']['max_input_length'], truncation=True, padding="max_length")
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(targets, max_length=config['data']['max_target_length'], truncation=True, padding="max_length")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    # Apply preprocessing with tqdm
    logging.info("Applying tokenization...")
    train_dataset = train_dataset.map(preprocess, batched=True, desc="Tokenizing train data", load_from_cache_file=False)
    val_dataset = val_dataset.map(preprocess, batched=True, desc="Tokenizing val data", load_from_cache_file=False)
    
    logging.info("Data preprocessing completed successfully.")
    return train_dataset, val_dataset
