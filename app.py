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
        "OpenRouter API Key", 
        type="password",
        help="Get your key at openrouter.ai"
    )
    
    model_name = st.selectbox(
        "Choose Model",
        [
            "anthropic/claude-3.5-sonnet",
            "anthropic/claude-3-opus",
            "openai/gpt-4-turbo",
            "openai/gpt-4o",
            "meta-llama/llama-3.1-70b-instruct",
        ]
    )
    
    st.divider()
    
    st.subheader("📋 Instructions")
    st.markdown("""
    1. Enter your OpenRouter API key
    2. Upload your text file
    3. Upload your codebook (CSV or Excel)
    4. Click "Code Constructs"
    5. Download results as CSV
    """)


col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Text Input")
    text_file = st.file_uploader(
        "Upload text file",
        type=['txt', 'csv'],
        help="Upload the text you want to code (TXT or CSV)",
        key="text_uploader"
    )
    
    if text_file:
        try:
            if text_file.name.endswith('.csv'):
                text_file.seek(0)
                try:
                    text_df = pd.read_csv(text_file)
                    if len(text_df.columns) == 1 and text_df.columns[0].startswith('Unnamed'):
                        text_file.seek(0)
                        text_content = text_file.read().decode('utf-8')
                    elif text_df.empty or all(text_df.columns.str.contains('Unnamed')):
                        text_file.seek(0)
                        text_content = text_file.read().decode('utf-8')
                    else:
                        
                        text_column = st.selectbox(
                            "Select text column",
                            options=text_df.columns.tolist(),
                            help="Choose which column contains the text to analyze",
                            key=f"text_col_{text_file.name}"
                        )
                        text_content = " ".join(text_df[text_column].astype(str).tolist())
                        
                except pd.errors.EmptyDataError:
                    st.error("CSV file appears to be empty or improperly formatted")
                    text_content = None
            else:
                text_file.seek(0)
                text_content = text_file.read().decode('utf-8')
            
            if text_content:
                with st.expander("Preview text"):
                    preview = text_content[:1000] + "..." if len(text_content) > 1000 else text_content
                    st.text_area("Text content", preview, height=200, disabled=True)
        except Exception as e:
            st.error(f"Error reading text file: {str(e)}")
            text_content = None

with col2:
    st.subheader("📚 Codebook")
    codebook_file = st.file_uploader(
        "Upload codebook",
        type=['csv', 'xlsx', 'txt'],
        help="CSV, Excel, or TXT file with construct definitions"
    )
    
    if codebook_file:
        if codebook_file.name.endswith('.csv'):
            codebook = pd.read_csv(codebook_file)
        elif codebook_file.name.endswith('.txt'):
            content = codebook_file.read().decode('utf-8')
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            
            constructs = []
            definitions = []
            
            for line in lines:
                
                if '\t' in line:
                    parts = line.split('\t', 1)
                    constructs.append(parts[0].strip())
                    definitions.append(parts[1].strip() if len(parts) > 1 else "")
                
                elif ':' in line:
                    parts = line.split(':', 1)
                    constructs.append(parts[0].strip())
                    definitions.append(parts[1].strip() if len(parts) > 1 else "")
            
            codebook = pd.DataFrame({
                'Construct': constructs,
                'Definition': definitions
            })
        else:
            codebook = pd.read_excel(codebook_file)
        
        with st.expander("Preview codebook"):
            st.dataframe(codebook, height=200)


if api_key:
    try:
        lm = dspy.LM(
            model=f'openrouter/{model_name}',
            api_key=api_key,
            api_base='https://openrouter.ai/api/v1'
        )
        dspy.configure(lm=lm)
        api_configured = True
    except Exception as e:
        st.error(f"Error configuring API: {str(e)}")
        api_configured = False
else:
    api_configured = False


class ConstructIdentification(dspy.Signature):
    """Identify which constructs from the codebook are present in the text."""
    text: str = dspy.InputField(desc="The text to analyze")
    codebook: str = dspy.InputField(desc="List of constructs with definitions")
    identified_constructs: List[str] = dspy.OutputField(desc="List of construct names found in the text")

class ConstructCoding(dspy.Signature):
    """Extract all instances of a construct from the text."""
    text: str = dspy.InputField(desc="The text to analyze")
    construct_name: str = dspy.InputField(desc="Name of the construct")
    construct_definition: str = dspy.InputField(desc="Definition of the construct")
    
    quotes: List[str] = dspy.OutputField(desc="List of exact quotes from text that exemplify the construct")
    confidences: List[float] = dspy.OutputField(desc="Confidence score (0 to 1) for each quote")


def code_constructs(text: str, codebook: pd.DataFrame):
    """Main function to code constructs in text using codebook"""
    
    
    codebook_str = "\n".join([
        f"- {row['Construct']}: {row['Definition']}" 
        for _, row in codebook.iterrows()
    ])
    
    
    identifier = dspy.Predict(ConstructIdentification)
    identification = identifier(text=text, codebook=codebook_str)
    
    
    coder = dspy.ChainOfThought(ConstructCoding)
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    identified = identification.identified_constructs
    if isinstance(identified, str):
        identified = [c.strip() for c in identified.split(',')]
    
    for idx, construct_name in enumerate(identified):
        status_text.text(f"Coding: {construct_name}")
        
        
        construct_row = codebook[codebook['Construct'].str.lower() == construct_name.lower()]
        
        if construct_row.empty:
            continue
        
        definition = construct_row.iloc[0]['Definition']
        
        
        coding = coder(
            text=text,
            construct_name=construct_name,
            construct_definition=definition
        )
        
        
        quotes = coding.quotes if isinstance(coding.quotes, list) else [coding.quotes]
        confidences = coding.confidences if isinstance(coding.confidences, list) else [coding.confidences]
        
        
        min_len = min(len(quotes), len(confidences))
        
        for i in range(min_len):
            results.append({
                'Construct': construct_name,
                'Quote': quotes[i],
                'Confidence': confidences[i]
            })
        
        progress_bar.progress((idx + 1) / len(identified))
    
    status_text.empty()
    progress_bar.empty()
    
    return pd.DataFrame(results)


if text_file and codebook_file and api_configured:
    st.divider()
    
    if st.button("🚀 Code Constructs", type="primary", use_container_width=True):
        with st.spinner("Processing... This may take a minute."):
            try:
                results_df = code_constructs(text_content, codebook)
                
                st.success("✅ Processing complete!")
                
               
                st.subheader("📊Results")
                st.dataframe(results_df, use_container_width=True)
                
                
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv,
                    file_name="coded_constructs.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
            except Exception as e:
                st.error(f"Error during processing: {str(e)}")
                st.exception(e)

elif not api_configured:
    st.info("👈 Please enter your OpenRouter API key in the sidebar to get started")
elif not text_file or not codebook_file:
    st.info("👆 Upload both text and codebook files to begin")


st.divider()
st.caption("Built with DSPy & Streamlit • Powered by OpenRouter")