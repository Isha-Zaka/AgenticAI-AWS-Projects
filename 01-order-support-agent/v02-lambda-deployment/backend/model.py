import os
import boto3
import json

from langchain_groq import ChatGroq


def create_model():
    """Create the external model integration."""
    client = boto3.client("secretmanager")
    
    secret = client.get_secret_value(
        SecretId= os.environ["MODEL_SECRET_ARN"]
    )
    
    api_key = json.loads(secret["SecretString"])["GROQ_API_KEY"]
    
    return ChatGroq(
        model=os.environ["MODEL_NAME"],
        api_key=api_key,
        vertexai=False,
        timeout=8,
        max_retries=0
    )
