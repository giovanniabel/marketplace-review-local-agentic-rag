import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter

def test_text_splitter_chunk_size():
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        length_function=len,
        is_separator_regex=False,
    )
    
    sample_text = "This is a long sample text that needs to be broken down into chunks. " * 10
    
    chunks = text_splitter.split_text(sample_text)
    
    assert len(chunks) > 1, "Text should be split into multiple chunks"
    
    # Text splitter might sometimes slightly exceed if no separators are found, but character splitter respects it strictly
    assert all(len(chunk) <= 100 for chunk in chunks), "Chunks must not exceed chunk_size"

def test_text_splitter_overlap():
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10,
        chunk_overlap=5,
        length_function=len,
        separators=[""]
    )
    
    sample_text = "abcdefghijklmnopqrstuvwxyz"
    chunks = text_splitter.split_text(sample_text)
    
    # Check if there are multiple chunks
    assert len(chunks) > 1
    
    # Optional: check if 'abcde' is in the first chunk, etc.
    assert chunks[0] == "abcdefghij"
    assert chunks[1].startswith("fghij") # Checking the overlap
