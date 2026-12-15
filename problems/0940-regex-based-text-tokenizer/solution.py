import re

def tokenize_text(text: str) -> list:
    """
    Split raw text into tokens using regex-based splitting on whitespace
    and punctuation. Returns a list of non-empty stripped tokens.
    """
    
    pattern = r"""(\s|--|[,.:;?_!"()'`])""" 
    tokens = re.split(pattern, text)
    result = []
    for token in tokens:
        token = token.strip()
        if token:
            result.append(token)
    return result