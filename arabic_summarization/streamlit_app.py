import streamlit as st
import logging
from src.inference import summarize_text
from src.utils import load_config, setup_logging

# Load config and setup logging
config = load_config("configs/config.yaml")
setup_logging(config['logging']['log_file'], config['logging']['log_level'])

st.title("Arabic Dialect Summarization App")
st.write("Enter a dialectal Arabic text (e.g., from educational video transcript) to get a concise MSA summary.")

# Input text area
input_text = st.text_area("Input Text", height=200)

# Summarize button
if st.button("Summarize"):
    if input_text:
        try:
            with st.spinner("Generating summary..."):
                summary = summarize_text(input_text, config['model']['output_dir'])
                st.success("Summary generated!")
                st.write(summary)
        except Exception as e:
            st.error(f"Error: {e}")
            logging.error(f"Streamlit app error: {e}")
    else:
        st.warning("Please enter some text.")

# Run: streamlit run streamlit_app.py