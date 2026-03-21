import os
import sys
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.abspath("multimodal-logic-bridge"))

from reasoning.llm_interpreter import LLMInterpreter, LLMConfig

def verify_gemini_init():
    print("Verifying Gemini Initialization with .env file...")
    
    # We don't manually set os.environ here. We want to see if LLMInterpreter picks it up from .env
    try:
        interpreter = LLMInterpreter()
        print(f"Detected Provider: {interpreter.config.provider}")
        print(f"Detected Model: {interpreter.config.model}")
        
        if interpreter.config.provider == "google":
            print("SUCCESS: Interpreter correctly loaded Gemini configuration from .env")
        else:
            print(f"FAILURE: Interpreter used {interpreter.config.provider} instead of google")
            
    except Exception as e:
        print(f"Error during initialization: {e}")

if __name__ == "__main__":
    verify_gemini_init()
