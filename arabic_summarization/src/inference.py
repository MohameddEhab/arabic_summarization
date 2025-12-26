import logging
from transformers import pipeline

def summarize_text(text: str, model_path: str, max_length: int = 50, min_length: int = 10) -> str:
    """
    Summarize a given text using the fine-tuned model.
    
    Args:
        text (str): Input text to summarize.
        model_path (str): Path to the fine-tuned model.
        max_length (int): Max length of summary.
        min_length (int): Min length of summary.
    
    Returns:
        str: Generated summary.
    """
    try:
        logging.info(f"Starting summarization for text: {text[:50]}...")
        
        summarizer = pipeline("summarization", model=model_path, tokenizer=model_path)
        summary = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)[0]["summary_text"]
        
        logging.info("Summarization completed successfully.")
        return summary
    
    except Exception as e:
        logging.error(f"Error in summarization: {e}")
        raise
