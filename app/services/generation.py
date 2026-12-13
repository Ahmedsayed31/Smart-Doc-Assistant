"""Generation service: builds the prompt and calls the Groq chat completion API."""
from groq import Groq

from app.core.config import settings

settings = settings()

NO_ANSWER = "I couldn't find this in the uploaded documents."

# The system prompt sets the rules. The user message carries the data (context + question).
SYSTEM_PROMPT = f"""You are a document assistant. Answer the question using ONLY the numbered context blocks provided.

Rules:
- If the context does not contain the answer, reply exactly: "{NO_ANSWER}"
- Never use outside knowledge, even if you know the answer.
- Cite the blocks you used, like [1] or [2].
- Be concise."""

class GenerationService:
    def __init__(self,model_name:str = settings.groq_model):
        self.client = Groq(api_key = settings.groq_api_key.get_secret_value())
        self.model_name = model_name

    def answer(self,question:str,context:str):
        if not context or not context.strip():
            return NO_ANSWER
        
        user_message = f"question:{question}\n\n context:{context}"

        response = self.client.chat.completions.create(
            model = self.model_name,
            messages = [
                {"role":"system","content":SYSTEM_PROMPT},
                {"role":"user","content":user_message}
            ],
            temperature=0
        )
        
        return response.choices[0].message.content