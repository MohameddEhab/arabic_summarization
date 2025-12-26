import argparse
import logging
from transformers import AutoTokenizer

from src.utils import load_config, setup_logging
from src.data_preprocessing import load_and_preprocess_data
from src.model_training import train_model
from src.inference import summarize_text

def main():
    parser = argparse.ArgumentParser(description="Arabic Summarization Project")
    parser.add_argument("--mode", type=str, choices=["train", "infer"], required=True, help="Mode: train or infer")
    parser.add_argument("--text", type=str, default="", help="Text to summarize (for infer mode)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()
    
    try:
        config = load_config(args.config)
        setup_logging(config['logging']['log_file'], config['logging']['log_level'])
        
        model_name = config['model']['model_name']
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if args.mode == "train":
            train_dataset, val_dataset = load_and_preprocess_data(config, tokenizer)
            train_model(train_dataset, val_dataset, tokenizer, config)
        
        elif args.mode == "infer":
            if not args.text:
                raise ValueError("Text is required for inference mode.")
            summary = summarize_text(args.text, config['model']['output_dir'])
            print(f"Summary: {summary}")
    
    except Exception as e:
        logging.error(f"Main execution error: {e}")
        raise

if __name__ == "__main__":
    main()
