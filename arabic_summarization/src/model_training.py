import logging
from typing import Dict
from transformers import AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments
from evaluate import load
from tqdm import tqdm

from .utils import ensure_dir

def train_model(train_dataset, val_dataset, tokenizer, config: Dict) -> None:
    """
    Fine-tune the AraBART model.
    
    Args:
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        tokenizer: Pretrained tokenizer.
        config (Dict): Configuration dictionary.
    """
    try:
        logging.info("Starting model fine-tuning.")
        
        # Load model
        model_name = config['model']['model_name']
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        logging.info(f"Loaded model: {model_name}")
        
        # Ensure output directories
        ensure_dir(config['model']['output_dir'])
        ensure_dir(config['model']['logging_dir'])
        
        # Training arguments
        training_args = Seq2SeqTrainingArguments(
            output_dir=config['model']['output_dir'],
            evaluation_strategy="epoch",
            learning_rate=config['training']['learning_rate'],
            per_device_train_batch_size=config['training']['train_batch_size'],
            per_device_eval_batch_size=config['training']['eval_batch_size'],
            weight_decay=config['training']['weight_decay'],
            save_total_limit=config['training']['save_total_limit'],
            num_train_epochs=config['training']['num_train_epochs'],
            predict_with_generate=True,
            fp16=config['training']['fp16'],
            logging_dir=config['model']['logging_dir'],
            logging_steps=100,
        )
        
        # Load ROUGE metric
        rouge = load("rouge")
        
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
            decoded_preds = [" ".join(pred.split()) for pred in tqdm(decoded_preds, desc="Decoding preds")]
            decoded_labels = [" ".join(label.split()) for label in tqdm(decoded_labels, desc="Decoding labels")]
            result = rouge.compute(predictions=decoded_preds, references=decoded_labels)
            return {"rouge1": result["rouge1"], "rouge2": result["rouge2"], "rougeL": result["rougeL"]}
        
        # Trainer
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,
        )
        
        # Train
        trainer.train()
        logging.info("Model fine-tuning completed.")
        
        # Save model
        model.save_pretrained(config['model']['output_dir'])
        tokenizer.save_pretrained(config['model']['output_dir'])
        logging.info(f"Model saved to {config['model']['output_dir']}")
    
    except Exception as e:
        logging.error(f"Error in model training: {e}")
        raise
