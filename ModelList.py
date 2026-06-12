# from google import genai
# import os
# from dotenv import load_dotenv 

# load_dotenv() 

# API_KEY = os.environ.get("GEMINI_API_KEY")

# def list_accessible_models():
#     if not API_KEY:
#         print("Error: Could not find 'GEMINI_API_KEY' in environment variables.")
#         return

#     client = genai.Client(api_key=API_KEY)
    
#     print("Models available to your API key:")
#     print("-" * 50)
    
#     for model in client.models.list():
#         if "generateContent" in model.supported_actions:
#             print(f"Model Name: {model.name}")
#             print(f"Description: {model.description}")
#             print("-" * 50)

# if __name__ == "__main__":
#     try:
#         list_accessible_models()
#     except Exception as e:
#         print(f"An error occurred: {e}")




from google import genai
import os
from dotenv import load_dotenv 

# Load environment variables from .env file
load_dotenv() 

API_KEY = os.environ.get("GEMINI_API_KEY")

def list_embedding_models():
    if not API_KEY:
        print("Error: Could not find 'GEMINI_API_KEY' in environment variables.")
        return

    # Initialize the client
    client = genai.Client(api_key=API_KEY)
    
    print(f"Embedding models available to your API key:")
    print("=" * 60)
    
    found_model = False
    
    # Iterate through all available models
    for model in client.models.list():
        # Check if the model supports 'embedContent'
        # We use .get() or attribute access depending on the SDK implementation
        actions = getattr(model, 'supported_actions', [])
        
        if "embedContent" in actions:
            found_model = True
            print(f"Model Name:  {model.name}")
            print(f"Version:     {model.version}")
            print(f"Description: {model.description}")
            print("-" * 60)
            
    if not found_model:
        print("No embedding models found with your current API key.")

if __name__ == "__main__":
    try:
        list_embedding_models()
    except Exception as e:
        print(f"An error occurred: {e}")