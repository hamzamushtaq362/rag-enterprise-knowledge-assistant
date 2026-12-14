import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    APP_NAME = os.getenv("APP_NAME", "Enterprise Knowledge Assistant")
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

settings = Settings()
