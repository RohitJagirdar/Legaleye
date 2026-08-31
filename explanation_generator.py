import os
import google.generativeai as genai

def get_gemini_api_key(api_key=None):
    """Retrieve Gemini API key from explicit argument, environment variable, or Streamlit secrets."""
    if api_key:
        return api_key
    key = os.environ.get("GEMINI_API_KEY")
    if key and key != "YOUR_KEY_HERE":
        return key
    try:
        import streamlit as st
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return None

class ExplanationGenerator:
    def __init__(self, model_name="gemini-2.0-flash", api_key=None):
        self.api_key = get_gemini_api_key(api_key)
        self.model = None
        if self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel(model_name)
            except Exception as e:
                self.init_error = str(e)
        else:
            self.init_error = "GEMINI_API_KEY is not set. Please set the GEMINI_API_KEY environment variable."

    def generate(self, query, context=""):
        if not self.model:
            return f"[Warning] Could not generate explanation: {getattr(self, 'init_error', 'Gemini API not configured')}"

        prompt = (
            "You are a legal expert. Explain the clause below in clear, simple terms so that a common man can understand it easily. "
            "Keep the explanation concise, direct, and focused. Provide the important points in bullet format without adding legal jargon.\n\n"
            f"Context (similar clauses for reference):\n{context}\n\n"
            f"Clause:\n{query}\n\n"
            "Explanation (in bullet points):"
        )

        try:
            response = self.model.generate_content(prompt)
            return response.text.strip() if response.text else "No legal explanation generated."
        except Exception as e:
            return f"[Error] Error generating explanation: {e}"


