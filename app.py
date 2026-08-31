import streamlit as st
import io
import os
from clause_extraction import extract_clauses_from_pdf
from clause_classification import ClauseClassifier
from clause_matching import ClauseMatcher
from explanation_generator import ExplanationGenerator
import prepare_ledgar_index

st.set_page_config(page_title="LegalEye - Legal Document Analyzer", layout="wide", page_icon="📄")

st.title("📄 LegalEye: Legal Document Analyzer")
st.write("Upload a contract PDF, extract clauses, classify legal categories, find similar precedents, and generate plain-English explanations.")

# Sidebar for Configuration
st.sidebar.header("⚙️ Configuration")
env_api_key = os.environ.get("GEMINI_API_KEY", "")
api_key_input = st.sidebar.text_input("Gemini API Key", value=env_api_key if env_api_key != "YOUR_KEY_HERE" else "", type="password", help="Enter your Google Gemini API key to enable AI explanations.")

if api_key_input:
    os.environ["GEMINI_API_KEY"] = api_key_input

@st.cache_resource(show_spinner="Loading NLP Models...")
def load_models(api_key=None):
    classifier = ClauseClassifier()
    matcher = ClauseMatcher('ledgar_index.faiss', 'ledgar_embeddings.npy')
    explanator = ExplanationGenerator(api_key=api_key)
    return classifier, matcher, explanator

# Initialize session state
if "file_ready" not in st.session_state:
    st.session_state.file_ready = False
if "file_buffer" not in st.session_state:
    st.session_state.file_buffer = None

uploaded_file = st.file_uploader("Upload Contract PDF", type=["pdf"])

if uploaded_file:
    st.session_state.file_buffer = io.BytesIO(uploaded_file.read())
    st.session_state.file_ready = True
    st.success("PDF uploaded and ready for analysis.")

if st.session_state.get("file_ready") and st.button("Run Analysis", type="primary"):
    with st.spinner("Preparing models and data..."):
        classifier, matcher, explanator = load_models(api_key_input or None)

        if not (os.path.exists("ledgar_index.faiss") and os.path.exists("ledgar_embeddings.npy")):
            st.info("FAISS index not found. Building LEDGAR index from dataset/zip...")
            try:
                prepare_ledgar_index.build_ledgar_index()
                matcher = ClauseMatcher('ledgar_index.faiss', 'ledgar_embeddings.npy')
            except Exception as e:
                st.warning(f"Could not build full FAISS index: {e}. Precedent matching may be limited.")

        # Process the in-memory PDF
        clauses = extract_clauses_from_pdf(st.session_state.file_buffer)
        st.write(f"**Extracted {len(clauses)} clauses.**")
        
        if not clauses:
            st.warning("No clauses were extracted. Please ensure the PDF contains extractable text.")
        else:
            for idx, clause in enumerate(clauses):
                with st.expander(f"📌 Clause {idx+1}", expanded=(idx == 0)):
                    st.markdown(f"**Clause Text:**\n> {clause}")

                    # Classification
                    label = classifier.classify([clause])[0]
                    st.markdown(f"**Legal Category:** `{label}`")

                    # Matching
                    matches = matcher.match(clause)
                    st.markdown("**Top Precedent Matches (LEDGAR):**")
                    context = []
                    for match in matches:
                        if match['id'] >= 0:
                            st.markdown(f"- **ID {match['id']}** *(Distance: {match['distance']:.4f})*: {match['text'][:150]}...")
                            context.append(f"Similar clause {match['id']}:\n{match['text']}")
                        else:
                            st.markdown(f"- *{match['text']}*")

                    # Explanation
                    context_str = "\n\n".join(context)
                    explanation = explanator.generate(clause, context_str)
                    st.markdown(f"**Plain-English Explanation:**\n\n{explanation}")

        # Reset session state for next run
        st.session_state.file_ready = False
        st.session_state.file_buffer = None

    st.success("Analysis complete!")

