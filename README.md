# Video-to-Knowledge Engine

A Streamlit app that turns YouTube videos into learning-ready knowledge briefs for busy professionals.

This is intentionally positioned beyond a basic "YouTube summarizer". The app extracts practical knowledge from a video and presents it as a structured brief with a TL;DR, insights, takeaways, chapters, concepts, and follow-up Q&A.

## Why This Matters for L&D

Long-form video is useful, but it is hard to reuse inside learning workflows. This project helps L&D teams and professionals convert video content into faster-to-review learning assets:

- Shorten time-to-insight for long talks, tutorials, and webinars
- Extract transferable concepts, frameworks, and skills
- Support role-based learning paths for managers, beginners, and specialists
- Enable question-led exploration of video content

## Features

- Paste a YouTube URL
- Fetch the transcript
- Generate a structured knowledge brief
- Choose from role-based summary lenses for leaders, managers, L&D, students, analysts, creators, and more
- Select transcript/caption language
- Generate summaries and answers in multiple languages
- Use fast generation mode for fewer OpenAI calls and quicker output
- Ask questions from the video transcript
- Extract concepts, frameworks, and skills
- Built-in quick start guide for first-time users

## Architecture

```mermaid
flowchart TD
    A["Streamlit Frontend"] --> B["Python App Layer"]
    B --> C["YouTube Transcript API"]
    C --> D["Chunking Layer"]
    D --> E["Single-pass or Parallel OpenAI Processing"]
    E --> F["Multilingual Structured Knowledge Brief"]
    F --> G["Video Q&A"]
```

## Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Set your OpenAI API key.

```bash
export OPENAI_API_KEY="your_api_key_here"
```

4. Run the app.

```bash
streamlit run app.py
```

## Optional Configuration

Set a different model if needed:

```bash
export OPENAI_MODEL="gpt-5"
```

## Portfolio Notes

Recommended GitHub sections:

- Problem statement
- Architecture diagram
- Screenshots
- Demo video
- Why this matters for L&D
- How it improves learning efficiency
- Future roadmap

## Future Roadmap

- Timestamped chapter links
- Whisper fallback for videos without captions
- More transcript language presets
- PDF or Markdown export
- Team knowledge base integration
- Saved prompt presets for different roles
- Transcript confidence and source traceability
