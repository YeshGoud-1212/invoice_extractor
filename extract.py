from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM
import streamlit as st
import json
import PyPDF2
from dotenv import load_dotenv
import os
load_dotenv()
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"


# ---------- Prompt ----------
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a professional Invoice Information Extractor.

Extract invoice details and return ONLY valid JSON
using this schema:

{{
  "invoice_number": null,
  "invoice_date": null,
  "seller_name": null,
  "buyer_name": null,
  "subtotal": null,
  "cgst": null,
  "sgst": null,
  "igst": null,
  "total_amount": null,
  "currency": null
}}

Rules:
- Missing fields → null
- No explanations
- Strict JSON only
"""
        ),
        ("human", "{invoice_text}")
    ]
)


# ---------- LLM ----------
llm = OllamaLLM(model="phi:latest", timeout=60)
parser = StrOutputParser()
chain = prompt | llm | parser

# ---------- Helpers ----------
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# ---------- UI ----------
st.set_page_config(page_title="Invoice Extractor", layout="centered")
st.title("📄 Invoice Extractor (LangChain + Ollama)")

uploaded_file = st.file_uploader("Upload Invoice (PDF)", type=["pdf"])
manual_text = st.text_area("Or paste invoice text")

invoice_text = ""

if uploaded_file:
    invoice_text = extract_text_from_pdf(uploaded_file)
elif manual_text:
    invoice_text = manual_text

if st.button("Extract Invoice Data") and invoice_text:
    with st.spinner("Extracting..."):
        raw_output = chain.invoke({"invoice_text": invoice_text})

        try:
            json_output = json.loads(raw_output)
            st.success("Extraction successful")
            st.json(json_output)
        except json.JSONDecodeError:
            st.error("Model did not return valid JSON")
            st.text(raw_output)
