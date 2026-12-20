import os

from langchain_groq import ChatGroq


def create_model():
    """Create the external model integration."""
    return ChatGroq(
        model=os.environ["MODEL_NAME"],
        api_key=os.environ["GOOGLE_API_KEY"],
        vertexai=False,
    )
