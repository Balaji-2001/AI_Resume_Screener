import streamlit as st
from engine_heuristics import calculate_heuristic_score
from engine_rag import ResumeRAGPipeline

# Initialize stateful RAG pipeline once across user sessions
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = ResumeRAGPipeline()

# --- Page Config & Styling ---
st.set_page_config(
    page_title="TalentPulse: Hybrid AI Screener",
    page_icon="🎯",
    layout="wide"
)

# Custom Title Block
st.markdown("<h1 style='text-align: left;'>🎯 TalentPulse: Hybrid AI Screener</h1>", unsafe_allow_html=True)

# --- Dual-Column Input Layout ---
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("### Job Description")
    job_desc = st.text_area(
        label="Paste Target Requirements",
        placeholder="Enter key technical requirements, toolstacks, and responsibilities...",
        height=250,
        label_visibility="collapsed"
    )

with col_right:
    st.markdown("### Upload Resume")
    resume_file = st.file_uploader(
        label="Upload Candidate CV",
        type=["pdf"],
        label_visibility="collapsed"
    )

st.markdown("---")

# --- Pipeline Trigger Processing ---
if st.button("Analyze Resume", type="primary"):
    if not job_desc.strip():
        st.warning("Please provide a valid Job Description before running the analysis.")
    elif not resume_file:
        st.warning("Please upload a candidate PDF resume file to evaluate.")
    else:
        # 1. Execute Background Metrics Layer
        score = calculate_heuristic_score(job_desc, resume_file)
        
        # Display the Heuristic Score prominently
        st.markdown(f"### Heuristic Score\n<h2 style='color: #FF4B4B;'>{score}/100</h2>", unsafe_allow_html=True)
        
        # 2. Run the Advanced RAG Deep Analysis Engine
        result = st.session_state.rag_pipeline.run_pipeline(job_desc, resume_file)
        
        st.markdown("### 👁️ AI Deep Insight")
        
        # Check if the result is structured JSON or raw string (safeguard)
        if isinstance(result, dict):
            insight_col1, insight_col2 = st.columns(2)
            
            with insight_col1:
                st.markdown("#### 💪 Core Strengths")
                strengths = result.get("strengths", [])
                if strengths:
                    for s in strengths:
                        st.markdown(f"• {s}")
                else:
                    st.info("No explicit strengths extracted for this match profile.")
                    
            with insight_col2:
                st.markdown("#### ⚠️ Identified Gaps")
                gaps = result.get("gaps", [])
                if gaps:
                    for g in gaps:
                        st.markdown(f"• {g}")
                else:
                    st.success("No glaring skill mismatches detected against requirements.")
        else:
            # Fallback wrapper if a plain text response is returned
            st.markdown(result)