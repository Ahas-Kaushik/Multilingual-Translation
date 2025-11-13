# Multilingual Translation App

This project is a simple local translation tool built with Python and Streamlit.  
It detects the language of any input text and translates it to English using the mBART-50 multilingual model.  
The app runs completely on your machine and does not require any backend server or external API.

## How It Works

1. Enter text in any language.  
2. The app detects the language automatically.  
3. The text is translated into English using the mBART-50 model.  
4. You can save the translation as a `.txt` file in the `data/txt_logs/` folder.

## Project Structure

```
multilingual_support/
│
├── app.py                      # Streamlit interface
├── multilingual_translator.py  # Translation logic
│
├── data/
│   └── txt_logs/               # Saved translations
│
└── assets/                     # Optional images
```

## Installation

Create and activate a virtual environment:

Windows:
```
python -m venv venv
venv\Scripts\activate
```

Mac/Linux:
```
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```
pip install streamlit transformers torch sentencepiece langdetect protobuf==3.20.1 pandas
```

If PyTorch fails on Windows:
```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Running the App

Run Streamlit from the project folder:

```
streamlit run app.py
```

This opens the interface in your browser.

## Saving Translations

After translating, click **Save Translation Log (.txt)**.  
A `.txt` file will be created in:

```
data/txt_logs/
```

Each file contains:
- Original text  
- Detected language  
- English translation  
- Timestamp  
