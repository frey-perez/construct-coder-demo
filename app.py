import streamlit as st
import pandas as pd
import dspy
from typing import List
import io
import re
from datetime import datetime


if "results_df" not in st.session_state:
    st.session_state.results_df = None
if "stopped" not in st.session_state:
    st.session_state.stopped = False
if "processing" not in st.session_state:
    st.session_state.processing = False

st.set_page_config(page_title="Construct Coder", page_icon="📊", layout="wide")

st.title("📊 Construct Coding Tool")
st.write("Upload your text and codebook to automatically code constructs using AI")


with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "OpenRouter API Key", type="password", help="Get your key at openrouter.ai"
    )

    st.subheader("Model Selection")
    model_options = [
        "google/gemini-2.5-pro",
        "google/gemini-2.5-flash",
        "google/gemini-2.5-flash-lite",
        "openai/gpt-5",
        "openai/gpt-5-mini",
        "anthropic/claude-sonnet-4",
        "anthropic/claude-3.5-haiku",
        "Custom (enter below)",
    ]

    model_selection = st.selectbox(
        "Choose Model",
        model_options,
    )

    if model_selection == "Custom (enter below)":
        model_name = st.text_input(
            "Enter custom model name",
            placeholder="e.g., anthropic/claude-3-opus",
            help="Enter the full model path as used by OpenRouter",
        )
    else:
        model_name = model_selection

    st.divider()

    st.subheader("📋 Instructions")
    st.markdown("""
    1. Enter your OpenRouter API key
    2. Upload your text file (or CSV with documents)
    3. Upload your codebook
    4. Optionally customize prompt
    5. Click "Code Constructs"
    6. Download results as CSV
    """)

# Main content area
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Text Input")
    text_file = st.file_uploader(
        "Upload text file",
        type=["txt", "csv"],
        help="Upload the text you want to code (TXT or CSV with document rows)",
        key="text_uploader",
    )

    text_content = None
    text_df = None
    is_multi_document = False
    doc_id_col = None
    text_col = None

    if text_file:
        try:
            if text_file.name.endswith(".csv"):
                text_file.seek(0)
                try:
                    text_df = pd.read_csv(text_file)

                    if len(text_df.columns) > 1 and not all(
                        text_df.columns.str.contains("Unnamed")
                    ):
                        is_multi_document = True
                        st.info("📁 Detected multi-document CSV format")

                        doc_id_col = st.selectbox(
                            "Select Document ID column",
                            options=text_df.columns.tolist(),
                            help="Column containing unique document identifiers",
                            key=f"doc_id_{text_file.name}",
                        )

                        text_col = st.selectbox(
                            "Select Text column",
                            options=[
                                col
                                for col in text_df.columns.tolist()
                                if col != doc_id_col
                            ],
                            help="Column containing the text to analyze",
                            key=f"text_col_{text_file.name}",
                        )

                        st.success(f"Will process {len(text_df)} documents")

                    else:
                        text_file.seek(0)
                        text_content = text_file.read().decode("utf-8")

                except pd.errors.EmptyDataError:
                    st.error("CSV file appears to be empty or improperly formatted")
            else:
                text_file.seek(0)
                text_content = text_file.read().decode("utf-8")

            if is_multi_document and text_df is not None:
                with st.expander("Preview documents"):
                    st.dataframe(text_df.head(5), height=200)
            elif text_content:
                with st.expander("Preview text"):
                    preview = (
                        text_content[:1000] + "..."
                        if len(text_content) > 1000
                        else text_content
                    )
                    st.text_area("Text content", preview, height=200, disabled=True)
        except Exception as e:
            st.error(f"Error reading text file: {str(e)}")

with col2:
    st.subheader("📚 Codebook")
    codebook_file = st.file_uploader(
        "Upload codebook",
        type=["csv", "xlsx", "txt"],
        help="CSV, Excel, or TXT file with construct definitions",
    )

    if codebook_file:
        if codebook_file.name.endswith(".csv"):
            codebook = pd.read_csv(codebook_file)
        elif codebook_file.name.endswith(".txt"):
            content = codebook_file.read().decode("utf-8")
            lines = [line.strip() for line in content.split("\n") if line.strip()]

            constructs = []
            definitions = []

            for line in lines:
                if "\t" in line:
                    parts = line.split("\t", 1)
                    constructs.append(parts[0].strip())
                    definitions.append(parts[1].strip() if len(parts) > 1 else "")
                elif ":" in line:
                    parts = line.split(":", 1)
                    constructs.append(parts[0].strip())
                    definitions.append(parts[1].strip() if len(parts) > 1 else "")

            codebook = pd.DataFrame(
                {"Construct": constructs, "Definition": definitions}
            )
        else:
            codebook = pd.read_excel(codebook_file)

        with st.expander("Preview codebook"):
            st.dataframe(codebook, height=200)


st.divider()
st.subheader("✏️ Customize Prompt (Optional)")

with st.expander("Edit Prompt Template"):
    st.markdown("""
    Use `{text}` and `{codebook}` as placeholders.
    
    The prompt should ask the LLM to identify ALL constructs in one pass and extract instances for each.
    """)

    default_prompt = """You are analyzing text to identify and extract instances of psychological constructs.

Text to analyze:
{text}

Codebook of constructs:
{codebook}

Instructions:
1. Identify which constructs from the codebook appear in the text
2. For each construct found, extract ALL instances where it appears
3. For each instance, provide:
   - The construct name
   - An exact quote from the text
   - A confidence score from 0 to 1

Format your response EXACTLY like this:
CONSTRUCT: [construct name]
QUOTE: [exact quote from text]
CONFIDENCE: [0-1 score]

CONSTRUCT: [construct name]
QUOTE: [another quote]
CONFIDENCE: [0-1 score]

(Continue for all instances of all constructs found)

Your response:"""

    custom_prompt = st.text_area(
        "Prompt Template",
        value=default_prompt,
        height=400,
        help="Single prompt that processes all constructs at once. Use {text} and {codebook} placeholders.",
    )


if api_key and model_name:
    try:
        lm = dspy.LM(
            model=f"openrouter/{model_name}",
            api_key=api_key,
            api_base="https://openrouter.ai/api/v1",
        )
        dspy.configure(lm=lm)
        api_configured = True
    except Exception as e:
        st.error(f"Error configuring API: {str(e)}")
        api_configured = False
else:
    api_configured = False


def call_llm(prompt: str) -> str:
    """Call LLM with a prompt using dspy"""
    response = dspy.Predict("prompt -> response")(prompt=prompt)
    return response.response


def parse_response(response: str) -> List[dict]:
    """Parse the LLM response to extract all construct instances"""
    results = []
    lines = response.strip().split("\n")

    current_construct = None
    current_quote = None
    current_confidence = None

    for line in lines:
        line = line.strip()

        if line.startswith("CONSTRUCT:"):
            current_construct = line.replace("CONSTRUCT:", "").strip()
        elif line.startswith("QUOTE:"):
            current_quote = line.replace("QUOTE:", "").strip()
        elif line.startswith("CONFIDENCE:"):
            conf_str = line.replace("CONFIDENCE:", "").strip()
            try:
                current_confidence = float(conf_str)
            except ValueError:
                current_confidence = 0.5

            if current_construct and current_quote and current_confidence is not None:
                results.append(
                    {
                        "construct": current_construct,
                        "quote": current_quote,
                        "confidence": current_confidence,
                    }
                )

                current_quote = None
                current_confidence = None

    return results


def code_single_document(
    text: str, codebook: pd.DataFrame, doc_id: str = None
) -> pd.DataFrame:
    """Code constructs in a single document - processes ALL constructs in one prompt"""

    codebook_str = "\n".join(
        [f"- {row['Construct']}: {row['Definition']}" for _, row in codebook.iterrows()]
    )

    prompt = custom_prompt.format(text=text, codebook=codebook_str)

    response = call_llm(prompt)

    instances = parse_response(response)

    results = []
    for instance in instances:
        result = {
            "Construct": instance["construct"],
            "Quote": instance["quote"],
            "Confidence": instance["confidence"],
        }
        if doc_id is not None:
            result["Document_ID"] = doc_id
        results.append(result)

    return pd.DataFrame(results)


def code_constructs(
    text_content: str = None,
    text_df: pd.DataFrame = None,
    doc_id_col: str = None,
    text_col: str = None,
    codebook: pd.DataFrame = None,
):
    """Main function to code constructs - loops through documents, all constructs per document"""

    all_results = []

    if "stop_requested" not in st.session_state:
        st.session_state.stop_requested = False

    if text_df is not None and doc_id_col and text_col:
        progress_bar = st.progress(0)
        status_text = st.empty()
        stop_button = st.button("⏹️ Stop Processing", key="stop_button")

        for idx, row in text_df.iterrows():
            # Check if stop was requested
            if stop_button or st.session_state.stop_requested:
                st.session_state.stop_requested = True
                st.warning(f"⚠️ Processing stopped at document {idx + 1}/{len(text_df)}")
                # Combine results collected so far
                if all_results:
                    final_df = pd.concat(all_results, ignore_index=True)
                    st.session_state.results_df = final_df
                    st.session_state.stopped = True
                return

            doc_id = str(row[doc_id_col])
            text = str(row[text_col])

            status_text.text(f"Processing document {idx + 1}/{len(text_df)}: {doc_id}")

            try:
                # Process all constructs for this document in one call
                doc_results = code_single_document(text, codebook, doc_id)
                if not doc_results.empty:
                    all_results.append(doc_results)
            except Exception as e:
                st.warning(f"Error processing document {doc_id}: {str(e)}")
                continue

            progress_bar.progress((idx + 1) / len(text_df))

        status_text.empty()
        progress_bar.empty()

    else:
        # Single document processing
        with st.spinner("Processing document..."):
            doc_results = code_single_document(text_content, codebook)
            if not doc_results.empty:
                all_results.append(doc_results)

    # Combine all results
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        st.session_state.results_df = final_df
        st.session_state.stopped = False
    else:
        st.session_state.results_df = pd.DataFrame(
            columns=["Document_ID", "Construct", "Quote", "Confidence"]
        )
        st.session_state.stopped = False


# Main execution
if text_file and codebook_file and api_configured:
    st.divider()

    if st.button("🚀 Code Constructs", type="primary", use_container_width=True):
        # Reset session state
        st.session_state.stop_requested = False
        st.session_state.results_df = None
        st.session_state.stopped = False
        st.session_state.processing = True

        with st.spinner("Processing... This may take a minute."):
            try:
                code_constructs(
                    text_content=text_content,
                    text_df=text_df,
                    doc_id_col=doc_id_col,
                    text_col=text_col,
                    codebook=codebook,
                )

                if not st.session_state.stop_requested:
                    st.success("✅ Processing complete!")

            except Exception as e:
                st.error(f"Error during processing: {str(e)}")
                st.exception(e)

    if (
        st.session_state.results_df is not None
        and not st.session_state.results_df.empty
    ):
        if st.session_state.stopped:
            st.warning("⚠️ Processing was stopped early. Showing partial results.")

        st.subheader("📊 Results")
        st.dataframe(st.session_state.results_df, use_container_width=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = text_file.name.rsplit(".", 1)[0]
        if st.session_state.stopped:
            filename = f"{base_filename}_constructs_partial_{timestamp}.csv"
        else:
            filename = f"{base_filename}_constructs_{timestamp}.csv"

        csv = st.session_state.results_df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download CSV",
            data=csv,
            file_name=filename,
            mime="text/csv",
            use_container_width=True,
        )

elif not api_configured:
    st.info(
        "👈 Please enter your OpenRouter API key and select a model in the sidebar to get started"
    )
elif not text_file or not codebook_file:
    st.info("👆 Upload both text and codebook files to begin")

# Footer
st.divider()
st.caption("Built with DSPy & Streamlit • Powered by OpenRouter")
