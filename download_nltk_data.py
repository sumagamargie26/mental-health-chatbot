# download_nltk_data.py

import nltk

def download_nltk_data():
    """
    This function downloads the NLTK data packages
    needed for your chatbot to work properly.
    """
    packages = ['punkt', 'stopwords', 'vader_lexicon']
    
    for package in packages:
        print(f"Downloading NLTK package: {package} ...")
        nltk.download(package)
    print("✅ All required NLTK data downloaded successfully.")

if __name__ == "__main__":
    download_nltk_data()
