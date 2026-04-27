import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components
from openai import OpenAI
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5")
FAST_SINGLE_PASS_WORD_LIMIT = 6500
STANDARD_CHUNK_SIZE = 1800
FAST_CHUNK_SIZE = 2600
MAX_PARALLEL_REQUESTS = 4
GENERATION_MODES = {
    "Fast": "Fewer calls and parallel processing for quicker briefs.",
    "Detailed": "More granular chunking for stronger coverage on long videos.",
}
ROLE_OPTIONS = {
    "Busy professional": "Explain this for a busy professional who wants the useful ideas quickly.",
    "Manager": "Explain this for a manager who needs decisions, risks, and team implications.",
    "Beginner": "Explain this for a beginner with plain language and minimal jargon.",
    "L&D specialist": "Explain this for an L&D specialist focusing on learning outcomes and skill transfer.",
    "Executive leader": "Explain this for an executive leader focusing on strategic implications, trade-offs, and decisions.",
    "Product manager": "Explain this for a product manager focusing on user problems, opportunities, priorities, and roadmap implications.",
    "Sales professional": "Explain this for a sales professional focusing on customer pain points, objections, positioning, and next-best actions.",
    "HR professional": "Explain this for an HR professional focusing on people impact, capability building, engagement, and change management.",
    "Teacher or trainer": "Explain this for a teacher or trainer focusing on lesson ideas, examples, discussion prompts, and learner activities.",
    "Student": "Explain this for a student focusing on exam-ready concepts, definitions, examples, and revision notes.",
    "Researcher": "Explain this for a researcher focusing on claims, evidence, assumptions, methods, and open questions.",
    "Entrepreneur": "Explain this for an entrepreneur focusing on market opportunities, risks, execution ideas, and practical next steps.",
    "Consultant": "Explain this for a consultant focusing on frameworks, diagnosis, recommendations, and client-ready talking points.",
    "Software engineer": "Explain this for a software engineer focusing on technical concepts, implementation details, tools, and trade-offs.",
    "Data analyst": "Explain this for a data analyst focusing on metrics, patterns, evidence, data questions, and analytical takeaways.",
    "Content creator": "Explain this for a content creator focusing on hooks, angles, audience value, repurposing ideas, and key messages.",
    "Career switcher": "Explain this for a career switcher focusing on transferable skills, learning path, beginner-friendly actions, and portfolio ideas.",
}
TRANSCRIPT_LANGUAGE_OPTIONS = {
    "Auto-detect available captions": None,
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
}
OUTPUT_LANGUAGE_OPTIONS = [
    "English",
    "Hindi",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Marathi",
    "Bengali",
    "Spanish",
    "French",
    "German",
]


def apply_theme() -> None:
    st.markdown(
        """
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    [data-testid="stSidebar"] {
        background: #f7f3ec;
        border-right: 1px solid #eadfce;
    }

    .hero {
        display: grid;
        grid-template-columns: minmax(0, 1.3fr) minmax(280px, 0.7fr);
        gap: 1.5rem;
        align-items: stretch;
        margin-bottom: 1.5rem;
    }

    .hero-copy {
        background: #101828;
        color: #ffffff;
        border-radius: 8px;
        padding: 2rem;
        min-height: 260px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .hero-copy h1 {
        font-size: 3rem;
        line-height: 1.05;
        margin: 0 0 0.9rem 0;
        letter-spacing: 0;
    }

    .hero-copy p {
        color: #d0d5dd;
        font-size: 1.05rem;
        margin: 0;
        max-width: 680px;
    }

    .visual-panel {
        background: #fff8e8;
        border: 1px solid #eadfce;
        border-radius: 8px;
        padding: 1.25rem;
        min-height: 260px;
        display: grid;
        gap: 0.75rem;
    }

    .signal-card {
        background: #ffffff;
        border: 1px solid #efe4d3;
        border-radius: 8px;
        padding: 1rem;
        display: grid;
        grid-template-columns: 2.2rem minmax(0, 1fr);
        gap: 0.75rem;
        align-items: center;
    }

    .signal-icon {
        width: 2.2rem;
        height: 2.2rem;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #e8f3ff;
        font-size: 1.1rem;
    }

    .signal-card strong {
        display: block;
        color: #182230;
        font-size: 0.98rem;
    }

    .signal-card span {
        display: block;
        color: #667085;
        font-size: 0.88rem;
        line-height: 1.35;
    }

    .input-shell {
        background: #ffffff;
        border: 1px solid #e4e7ec;
        border-radius: 8px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }

    .section-label {
        color: #344054;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
    }

    .stButton > button {
        border-radius: 8px;
        min-height: 3rem;
        font-weight: 700;
    }

    @media (max-width: 900px) {
        .hero {
            grid-template-columns: 1fr;
        }

        .hero-copy h1 {
            font-size: 2.2rem;
        }
    }
</style>
""",
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
<div class="hero">
    <div class="hero-copy">
        <h1>Video-to-Knowledge Engine</h1>
        <p>Turn long YouTube videos into clear learning briefs, role-based insights, and question-led takeaways.</p>
    </div>
    <div class="visual-panel" aria-label="Knowledge engine features">
        <div class="signal-card">
            <div class="signal-icon">⚡</div>
            <div><strong>30-second TL;DR</strong><span>Get the core message without replaying the full video.</span></div>
        </div>
        <div class="signal-card">
            <div class="signal-icon">🧭</div>
            <div><strong>Role-based lens</strong><span>Switch between manager, beginner, professional, and L&D views.</span></div>
        </div>
        <div class="signal-card">
            <div class="signal-icon">🌐</div>
            <div><strong>Multilingual output</strong><span>Generate summaries and answers in your preferred language.</span></div>
        </div>
        <div class="signal-card">
            <div class="signal-icon">💬</div>
            <div><strong>Ask the video</strong><span>Use the transcript as a searchable learning companion.</span></div>
        </div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_onboarding() -> None:
    with st.expander("👋 Quick start guide", expanded=True):
        step_1, step_2, step_3, step_4 = st.columns(4)
        with step_1:
            st.markdown("**1. Paste a video**")
            st.caption("Use any YouTube URL that has captions or a transcript available.")
        with step_2:
            st.markdown("**2. Choose your lens**")
            st.caption("Pick the persona, transcript language, and output language from the sidebar.")
        with step_3:
            st.markdown("**3. Generate the brief**")
            st.caption("Get a TL;DR, key insights, takeaways, chapters, and concepts.")
        with step_4:
            st.markdown("**4. Ask follow-ups**")
            st.caption("Use the Q&A section to ask questions based only on the video transcript.")


def render_video_preview(url: str) -> None:
    video_id = extract_video_id(url) if url else None

    st.markdown('<div class="section-label">Video Preview</div>', unsafe_allow_html=True)
    if not video_id:
        st.info("Paste a valid YouTube link to preview the video here.")
        return

    components.html(
        f"""
<iframe
    width="100%"
    height="315"
    src="https://www.youtube.com/embed/{video_id}"
    title="YouTube video preview"
    frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
</iframe>
""",
        height=330,
    )


def get_api_key() -> Optional[str]:
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return st.secrets["OPENAI_API_KEY"]
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY")


def build_client() -> OpenAI:
    api_key = get_api_key()
    if not api_key:
        st.error("Add your OpenAI API key as OPENAI_API_KEY in your environment or Streamlit secrets.")
        st.stop()
    return OpenAI(api_key=api_key)


def extract_video_id(url: str) -> Optional[str]:
    patterns = [
        r"(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]{11})",
        r"youtube\.com/embed/([a-zA-Z0-9_-]{11})",
        r"youtube\.com/shorts/([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


@st.cache_data(show_spinner=False)
def get_transcript(video_id: str, language_code: Optional[str]) -> str:
    try:
        transcript = fetch_transcript(video_id, language_code=language_code)
    except NoTranscriptFound:
        transcript = fetch_transcript(video_id)
    except TranscriptsDisabled as exc:
        raise RuntimeError("This video does not have transcripts enabled.") from exc

    return " ".join(segment["text"].strip() for segment in transcript if segment["text"].strip())


def fetch_transcript(video_id: str, language_code: Optional[str] = None) -> List[Dict]:
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        if language_code:
            return YouTubeTranscriptApi.get_transcript(video_id, languages=[language_code])
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        return next(iter(transcript_list)).fetch()

    api = YouTubeTranscriptApi()
    if language_code:
        transcript = api.fetch(video_id, languages=[language_code])
    else:
        transcript = next(iter(api.list(video_id))).fetch()
    return transcript.to_raw_data()


def chunk_text(text: str, chunk_size: int = STANDARD_CHUNK_SIZE) -> List[str]:
    words = text.split()
    return [" ".join(words[index : index + chunk_size]) for index in range(0, len(words), chunk_size)]


def call_openai(client: OpenAI, prompt: str, model: str = DEFAULT_MODEL) -> str:
    response = client.responses.create(model=model, input=prompt)
    return response.output_text.strip()


def summarize_chunk(
    client: OpenAI, chunk: str, role_instruction: str, output_language: str, model: str
) -> str:
    prompt = f"""
You are building a video-to-knowledge engine for busy professionals.

Summarize this transcript chunk using the lens below:
{role_instruction}

Write the entire response in {output_language}.

Return:
- Important points
- Key insights
- Useful examples or frameworks, if present

Transcript chunk:
{chunk}
"""
    return call_openai(client, prompt, model)


def build_knowledge_summary(
    client: OpenAI, chunk_summaries: List[str], role_instruction: str, output_language: str, model: str
) -> str:
    combined = "\n\n".join(chunk_summaries)
    prompt = f"""
Combine these partial video notes into one polished knowledge brief.

Audience lens:
{role_instruction}

Write the entire brief in {output_language}. Translate headings naturally while keeping the same structure.

Use this exact structure:

## TL;DR
3 short lines.

## Key Insights
5 bullets.

## Actionable Takeaways
3 bullets that start with strong verbs.

## Chapter-wise Breakdown
Create 4-7 logical chapters. Use descriptive chapter names.

## Concepts, Frameworks, and Skills
List the most important concepts, frameworks, or skills mentioned.

Partial notes:
{combined}
"""
    return call_openai(client, prompt, model)


def build_single_pass_summary(
    client: OpenAI, transcript: str, role_instruction: str, output_language: str, model: str
) -> str:
    prompt = f"""
Create a polished knowledge brief directly from this video transcript.

Audience lens:
{role_instruction}

Write the entire brief in {output_language}. Translate headings naturally while keeping the same structure.

Use this exact structure:

## TL;DR
3 short lines.

## Key Insights
5 bullets.

## Actionable Takeaways
3 bullets that start with strong verbs.

## Chapter-wise Breakdown
Create 4-7 logical chapters. Use descriptive chapter names.

## Concepts, Frameworks, and Skills
List the most important concepts, frameworks, or skills mentioned.

Transcript:
{transcript}
"""
    return call_openai(client, prompt, model)


def generate_knowledge_brief(
    client: OpenAI,
    transcript: str,
    role_instruction: str,
    output_language: str,
    model: str,
    generation_mode: str,
) -> str:
    word_count = len(transcript.split())
    if generation_mode == "Fast" and word_count <= FAST_SINGLE_PASS_WORD_LIMIT:
        return build_single_pass_summary(client, transcript, role_instruction, output_language, model)

    chunk_size = FAST_CHUNK_SIZE if generation_mode == "Fast" else STANDARD_CHUNK_SIZE
    chunks = chunk_text(transcript, chunk_size=chunk_size)

    if generation_mode == "Fast" and len(chunks) > 1:
        workers = min(MAX_PARALLEL_REQUESTS, len(chunks))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            chunk_summaries = list(
                executor.map(
                    lambda chunk: summarize_chunk(
                        client,
                        chunk,
                        role_instruction,
                        output_language,
                        model,
                    ),
                    chunks,
                )
            )
    else:
        chunk_summaries = [
            summarize_chunk(
                client,
                chunk,
                role_instruction,
                output_language,
                model,
            )
            for chunk in chunks
        ]

    return build_knowledge_summary(client, chunk_summaries, role_instruction, output_language, model)


def answer_question(
    client: OpenAI,
    transcript: str,
    question: str,
    role_instruction: str,
    output_language: str,
    model: str,
) -> str:
    prompt = f"""
Answer the question using only the transcript context below.
If the answer is not supported by the transcript, say that clearly.

Audience lens:
{role_instruction}

Write the answer in {output_language}.

Question:
{question}

Transcript:
{transcript}
"""
    return call_openai(client, prompt, model)


def render_sidebar() -> Dict[str, str]:
    with st.sidebar:
        st.header("⚙️ Settings")
        selected_role = st.selectbox("🎯 Summary lens", list(ROLE_OPTIONS.keys()))
        transcript_language = st.selectbox("🎬 Transcript language", list(TRANSCRIPT_LANGUAGE_OPTIONS.keys()))
        output_language = st.selectbox("🌐 Output language", OUTPUT_LANGUAGE_OPTIONS)
        generation_mode = st.radio("⚡ Generation mode", list(GENERATION_MODES.keys()), horizontal=True)
        st.caption(GENERATION_MODES[generation_mode])
        model = st.text_input("🧠 OpenAI model", value=DEFAULT_MODEL)
        st.caption("Set OPENAI_API_KEY before running the app.")
    return {
        "role": selected_role,
        "instruction": ROLE_OPTIONS[selected_role],
        "transcript_language": transcript_language,
        "transcript_language_code": TRANSCRIPT_LANGUAGE_OPTIONS[transcript_language],
        "output_language": output_language,
        "generation_mode": generation_mode,
        "model": model,
    }


def main() -> None:
    st.set_page_config(page_title="Video-to-Knowledge Engine", page_icon="🎓", layout="wide")
    apply_theme()

    settings = render_sidebar()

    render_hero()
    render_onboarding()

    input_column, preview_column = st.columns([1.1, 0.9], gap="large")
    with input_column:
        st.markdown('<div class="input-shell">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Create Knowledge Brief</div>', unsafe_allow_html=True)
        url = st.text_input(
            "Paste a YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            label_visibility="collapsed",
        )
        generate = st.button("✨ Generate Knowledge Brief", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    with preview_column:
        st.markdown('<div class="input-shell">', unsafe_allow_html=True)
        render_video_preview(url)
        st.markdown("</div>", unsafe_allow_html=True)

    if "transcript" not in st.session_state:
        st.session_state.transcript = ""
    if "summary" not in st.session_state:
        st.session_state.summary = ""

    if generate:
        video_id = extract_video_id(url)
        if not video_id:
            st.warning("Please paste a valid YouTube watch, shorts, embed, or youtu.be URL.")
            return

        try:
            client = build_client()
            with st.spinner("Fetching transcript..."):
                transcript = get_transcript(video_id, settings["transcript_language_code"])
                st.session_state.transcript = transcript

            with st.spinner("Extracting knowledge from the video..."):
                st.session_state.summary = generate_knowledge_brief(
                    client,
                    transcript,
                    settings["instruction"],
                    settings["output_language"],
                    settings["model"],
                    settings["generation_mode"],
                )
        except Exception as exc:
            st.error(f"Could not process this video: {exc}")
            return

    if st.session_state.summary:
        st.success("Knowledge brief ready.")
        summary_tab, transcript_tab = st.tabs(["📌 Knowledge Brief", "📝 Transcript Preview"])
        with summary_tab:
            st.markdown(st.session_state.summary)
        with transcript_tab:
            st.text_area(
                "Transcript",
                value=st.session_state.transcript[:6000],
                height=260,
                label_visibility="collapsed",
            )

    if st.session_state.transcript:
        st.divider()
        st.header("💬 Ask Anything From the Video")
        question = st.text_input("Your question", placeholder="What should I apply from this video?")
        if st.button("Ask") and question:
            client = build_client()
            with st.spinner("Answering from the transcript..."):
                answer = answer_question(
                    client,
                    st.session_state.transcript,
                    question,
                    settings["instruction"],
                    settings["output_language"],
                    settings["model"],
                )
            st.markdown(answer)


if __name__ == "__main__":
    main()
