import logging
import os
import yaml
from typing import Dict
from pathlib import Path

def setup_logging(log_file: str, log_level: str = "INFO") -> None:
    """
    Initialize logging with file and console handlers.
    
    Args:
        log_file (str): Path to the log file.
        log_level (str): Logging level (e.g., INFO, DEBUG).
    """
    try:
        logging.basicConfig(
            level=getattr(logging, log_level),
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        logging.info(f"Logging initialized with file: {log_file}")
    except Exception as e:
        print(f"Error setting up logging: {e}")
        raise

def load_config(config_path: str) -> Dict:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path (str): Path to the YAML config file.
        
    Returns:
        Dict: Configuration dictionary.
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        logging.info(f"Loaded configuration from {config_path}")
        return config
    except FileNotFoundError:
        logging.error(f"Config file {config_path} not found")
        raise
    except Exception as e:
        logging.error(f"Error loading config: {e}")
        raise

def ensure_dir(directory: str) -> None:
    """
    Create directory if it doesn't exist.
    
    Args:
        directory (str): Directory path to create.
    """
    try:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logging.info(f"Ensured directory exists: {directory}")
    except Exception as e:
        logging.error(f"Error creating directory {directory}: {e}")
        raise
