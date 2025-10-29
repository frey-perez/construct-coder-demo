import streamlit as st
import pandas as pd
import dspy
from typing import List
import io

st.set_page_config(page_title="Construct Coder", page_icon="📊", layout="wide")

st.title("📊 Construct Coding Tool")
st.write("Upload your text and codebook to automatically code constructs using AI")


with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "OpenRouter API Key", type="password", help="Get your key at openrouter.ai"
    )

    model_name = st.selectbox(
        "Choose Model",
        [
            "google/gemini-2.5-pro",
            "google/gemini-2.5-flash",
            "google/gemini-2.5-flash-lite",
            "openai/gpt-5",
            "openai/gpt-5-mini",
            "anthropic/claude-sonnet-4",
            "anthropic/claude-3.5-haiku",
        ],
    )

    st.divider()

    st.subheader("📋 Instructions")
    st.markdown("""
    1. Enter your OpenRouter API key
    2. Upload your text file (or CSV with documents)
    3. Upload your codebook
    4. Optionally customize prompts
    5. Click "Code Constructs"
    6. Download results as CSV
    """)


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
st.subheader("✏️ Customize Prompts (Optional)")

with st.expander("Edit Prompt Templates"):
    st.markdown(
        "Use `{text}`, `{codebook}`, `{construct_name}`, and `{construct_definition}` as placeholders"
    )

    default_identification_prompt = """You are analyzing text to identify psychological constructs.

Text to analyze:
{text}

Available constructs from codebook:
{codebook}

Please identify which of these constructs are present in the text. Return ONLY a comma-separated list of construct names that appear in the text.

Identified constructs:"""

    default_coding_prompt = """You are extracting specific instances of a psychological construct from text.

Text to analyze:
{text}

Construct: {construct_name}
Definition: {construct_definition}

Find ALL instances where this construct appears in the text. For each instance:
1. Extract the exact quote
2. Assign a confidence score from 0 to 1

Return your response in this exact format:
QUOTE: [exact quote from text]
CONFIDENCE: [score between 0 and 1]

(Repeat for each instance found)

Your response:"""

    identification_prompt = st.text_area(
        "Identification Prompt",
        value=default_identification_prompt,
        height=200,
        help="Prompt to identify which constructs are present",
    )

    coding_prompt = st.text_area(
        "Coding Prompt",
        value=default_coding_prompt,
        height=300,
        help="Prompt to extract specific instances of each construct",
    )


if api_key:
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


def parse_coding_response(response: str) -> List[dict]:
    """Parse the LLM response to extract quotes and confidences"""
    results = []
    lines = response.strip().split("\n")

    current_quote = None
    current_confidence = None

    for line in lines:
        line = line.strip()
        if line.startswith("QUOTE:"):
            current_quote = line.replace("QUOTE:", "").strip()
        elif line.startswith("CONFIDENCE:"):
            conf_str = line.replace("CONFIDENCE:", "").strip()
            try:
                current_confidence = float(conf_str)
            except ValueError:
                current_confidence = 0.5

            if current_quote and current_confidence is not None:
                results.append(
                    {"quote": current_quote, "confidence": current_confidence}
                )
                current_quote = None
                current_confidence = None

    return results


def code_single_document(
    text: str, codebook: pd.DataFrame, doc_id: str = None
) -> pd.DataFrame:
    """Code constructs in a single document"""

    codebook_str = "\n".join(
        [f"- {row['Construct']}: {row['Definition']}" for _, row in codebook.iterrows()]
    )

    id_prompt = identification_prompt.format(text=text, codebook=codebook_str)
    identification_response = call_llm(id_prompt)

    identified = [c.strip() for c in identification_response.split(",") if c.strip()]

    results = []
    for construct_name in identified:
        construct_row = codebook[
            codebook["Construct"].str.lower() == construct_name.lower()
        ]

        if construct_row.empty:
            continue

        definition = construct_row.iloc[0]["Definition"]

        code_prompt = coding_prompt.format(
            text=text, construct_name=construct_name, construct_definition=definition
        )
        coding_response = call_llm(code_prompt)

        instances = parse_coding_response(coding_response)

        for instance in instances:
            result = {
                "Construct": construct_name,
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
    """Main function to code constructs - handles both single and multi-document"""

    all_results = []

    stop_placeholder = st.empty()
    stopped = False

    if text_df is not None and doc_id_col and text_col:
        progress_bar = st.progress(0)
        status_text = st.empty()

        for idx, row in text_df.iterrows():
            if stop_placeholder.button("⏹️ Stop Processing", key=f"stop_{idx}"):
                stopped = True
                st.warning(f"⚠️ Processing stopped at document {idx + 1}/{len(text_df)}")
                break

            doc_id = str(row[doc_id_col])
            text = str(row[text_col])

            status_text.text(f"Processing document {idx + 1}/{len(text_df)}: {doc_id}")

            try:
                doc_results = code_single_document(text, codebook, doc_id)
                all_results.append(doc_results)
            except Exception as e:
                st.warning(f"Error processing document {doc_id}: {str(e)}")
                continue

            progress_bar.progress((idx + 1) / len(text_df))

        status_text.empty()
        progress_bar.empty()
        stop_placeholder.empty()

    else:
        with st.spinner("Processing document..."):
            doc_results = code_single_document(text_content, codebook)
            all_results.append(doc_results)

    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        return final_df, stopped
    else:
        return pd.DataFrame(
            columns=["Document_ID", "Construct", "Quote", "Confidence"]
        ), stopped


# Main execution
if text_file and codebook_file and api_configured:
    st.divider()

    if st.button("🚀 Code Constructs", type="primary", use_container_width=True):
        with st.spinner("Processing... This may take a minute."):
            try:
                results_df, stopped = code_constructs(
                    text_content=text_content,
                    text_df=text_df,
                    doc_id_col=doc_id_col,
                    text_col=text_col,
                    codebook=codebook,
                )

                if stopped:
                    st.warning(
                        "⚠️ Processing was stopped early. Showing partial results."
                    )
                else:
                    st.success("✅ Processing complete!")

                if not results_df.empty:
                    st.subheader("📊 Results")
                    st.dataframe(results_df, use_container_width=True)

                    # Download button
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="⬇️ Download CSV",
                        data=csv,
                        file_name="coded_constructs_partial.csv"
                        if stopped
                        else "coded_constructs.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                else:
                    st.info("No results to display")

            except Exception as e:
                st.error(f"Error during processing: {str(e)}")
                st.exception(e)

elif not api_configured:
    st.info("👈 Please enter your OpenRouter API key in the sidebar to get started")
elif not text_file or not codebook_file:
    st.info("👆 Upload both text and codebook files to begin")


st.divider()
st.caption("Built with DSPy & Streamlit • Powered by OpenRouter")
