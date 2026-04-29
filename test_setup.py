from dotenv import load_dotenv
load_dotenv()

import os
import anthropic
import langchain
import chromadb

if os.getenv("ANTHROPIC_API_KEY"):
    print("All good!")
else:
    print("Key not loaded")