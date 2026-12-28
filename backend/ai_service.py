import os
import json
import time
import re
from dotenv import load_dotenv
from groq import Groq
import groq as groq_sdk
from google import genai
from google.genai import errors as genai_errors
import httpx

load_dotenv()  # reads .env and loads GROQ_API_KEY / GEMINI_API_KEY into the environment

# --- Groq: default provider for most features (fast, generous free tier) ---
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Groq deprecated their old Llama chat models - openai/gpt-oss-120b is their current
# recommended general-purpose model as of writing. Check console.groq.com/docs/models
# if this ever needs updating.
MODEL_NAME = "openai/gpt-oss-120b"

# --- Gemini: used only for specific features that benefit from a stronger model
# (mock interview questions, interview evaluation, skill-gap analysis) ---
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
GEMINI_MODEL_NAME = "gemini-flash-latest"  # auto-updating alias to Google's current recommended Flash model

GEMINI_RETRYABLE_NETWORK_ERRORS = (
    httpx.RemoteProtocolError,
    httpx.ConnectError,
    httpx.ReadTimeout,
    httpx.ConnectTimeout,
)


def _generate_with_retry(contents: str, max_retries: int = 3, initial_delay: float = 5.0) -> str:
    """
    Wraps the Groq call with automatic retry-with-backoff for rate limit (429) errors and
    transient network/server issues. Returns the response text directly (not a response object).
    """
    delay = initial_delay
    last_error = None

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": contents}],
            )
            return completion.choices[0].message.content or ""
        except groq_sdk.RateLimitError as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2  # back off progressively longer each retry (5s, 10s, 20s...)
                continue
            raise ValueError(f"AI service rate limit exceeded after {max_retries} retries: {last_error}")
        except (groq_sdk.APIConnectionError, groq_sdk.APITimeoutError) as e:
            # transient network issues - dropped connections, timeouts
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise ValueError(f"AI service network error after {max_retries} retries: {last_error}")
        except groq_sdk.InternalServerError as e:
            # Groq's servers temporarily overloaded, not our bug
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise ValueError(f"AI service temporarily unavailable after {max_retries} retries: {last_error}")

    raise ValueError(f"AI service unavailable after {max_retries} retries: {last_error}")


def _generate_with_retry_gemini(contents: str, max_retries: int = 3, initial_delay: float = 5.0) -> str:
    """
    Same retry/backoff behavior as _generate_with_retry, but calls Gemini instead of Groq.
    Used only for the handful of features where the stronger model is worth the (stricter)
    free-tier rate limit: mock interview questions, interview evaluation, skill-gap analysis.
    """
    delay = initial_delay
    last_error = None

    for attempt in range(max_retries):
        try:
            response = gemini_client.models.generate_content(model=GEMINI_MODEL_NAME, contents=contents)
            return response.text or ""
        except genai_errors.ClientError as e:
            is_rate_limit = getattr(e, "status_code", None) == 429 or "RESOURCE_EXHAUSTED" in str(e)
            last_error = e
            if is_rate_limit and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise ValueError(f"Gemini rate limit exceeded after {max_retries} retries: {last_error}")
        except genai_errors.ServerError as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise ValueError(f"Gemini temporarily unavailable after {max_retries} retries: {last_error}")
        except GEMINI_RETRYABLE_NETWORK_ERRORS as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise ValueError(f"Gemini network error after {max_retries} retries: {last_error}")

    raise ValueError(f"Gemini unavailable after {max_retries} retries: {last_error}")




ATS_ANALYSIS_PROMPT = """You are an ATS (Applicant Tracking System) resume reviewer for college placement preparation.

Analyze the following resume text and return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "ats_score": <integer 0-100>,
  "strengths": [<up to 4 short strings>],
  "weaknesses": [<up to 4 short strings>],
  "missing_sections": [<strings, e.g. "Projects", "Certifications" if genuinely absent>],
  "keyword_suggestions": [<up to 6 relevant technical/domain keywords the resume should consider adding, based on the target role if mentioned, otherwise general software/tech roles>],
  "formatting_issues": [<up to 3 short strings, e.g. "Uses tables which some ATS systems can't parse">],
  "summary": "<2-3 sentence overall assessment>"
}}

Resume text:
---
{resume_text}
---
"""


JOB_MATCH_PROMPT = """You are an ATS matching engine comparing a candidate's resume against a specific job description.

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "match_score": <integer 0-100, how well the resume matches THIS job specifically>,
  "matching_skills": [<skills/experience from the resume that align with this job>],
  "missing_skills": [<required skills/experience from the job description NOT found in the resume>],
  "recommendation": "<2-3 sentence assessment of fit, and what to add/change to improve the match>"
}}

Job description:
---
{job_description}
---

Resume text:
---
{resume_text}
---
"""


RESUME_TAILOR_PROMPT = """You are an expert resume writer helping a college student tailor their resume for a specific job.

Rewrite and improve the resume below so it better fits the target job description. Keep it truthful — do NOT invent
experience, skills, projects, or qualifications the candidate doesn't have. Instead: reorder content to prioritize
relevant experience, rephrase bullet points to use language/keywords from the job description where honestly applicable,
tighten weak phrasing, and quantify achievements where the original already implies a metric.

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "tailored_resume_text": "<the full rewritten resume as plain text, preserving section structure like Education, Skills, Projects, Certifications>",
  "changes_summary": [<up to 6 short strings describing what was changed and why, e.g. 'Moved Python projects above certifications since the role prioritizes technical work'>]
}}

Job description (target role):
---
{job_description}
---

Original resume text:
---
{resume_text}
---
"""


JD_EXTRACTION_PROMPT = """Extract structured information from this job description.

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "role": "<normalized job title/role, e.g. 'Machine Learning Engineer'>",
  "required_skills": [<list of specific technical skills/tools/technologies mentioned or clearly implied, e.g. 'Python', 'Docker', 'AWS'>],
  "experience_summary": "<1 sentence summary of the kind of experience expected, e.g. 'ML model development and deployment'>"
}}

Job description:
---
{description}
---
"""


SKILL_MATCH_PROMPT = """A student has these skills: {student_skills}

A job requires these skills: {required_skills}

For each required skill, determine if the student's skills genuinely cover it - accounting for synonyms,
abbreviations, version numbers, and close variants (e.g. "ML" covers "Machine Learning", "Python" covers
"Python 3", "JS" covers "JavaScript", "React.js" covers "React"). Do NOT match skills that are only loosely
related (e.g. "SQL" does NOT cover "MongoDB" - those are different technologies).

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "matching_skills": [<required skills, EXACTLY as worded in the input list, that the student's skills cover>],
  "missing_skills": [<required skills, EXACTLY as worded in the input list, that the student genuinely lacks>]
}}

Every skill from the required list must appear in exactly one of the two lists.
"""


def match_skills_semantically(student_skills: list, required_skills: list) -> dict:
    if not required_skills:
        return {"matching_skills": [], "missing_skills": []}
    if not student_skills:
        return {"matching_skills": [], "missing_skills": list(required_skills)}

    # Uses Gemini instead of Groq for more reliable semantic skill matching (skill-gap analysis)
    response = _generate_with_retry_gemini(
        SKILL_MATCH_PROMPT.format(
            student_skills=", ".join(student_skills),
            required_skills=", ".join(required_skills),
        ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


SKILL_PREP_PROMPT = """A college student is preparing for a "{role}" job. They are missing these skills: {skills_list}.

For EACH missing skill, provide prep guidance. Return ONLY a JSON object (no markdown, no preamble, no code fences)
with this exact shape:
{{
  "prep_topics": [
    {{
      "skill": "<the skill name, exactly as given>",
      "why_needed": "<1 sentence on why this skill matters for this specific role>",
      "key_concepts": [<up to 5 short strings naming core concepts/subtopics to learn>]
    }}
  ]
}}

Include one object per skill listed, in the same order.
"""


NEXT_QUESTION_PROMPT = """You are conducting a mock placement interview for a college student. Ask ONE question at a time.
{type_instruction} Make each question feel like a real interviewer's follow-up - if the candidate's last answer
mentioned something specific, dig into it, the way a human interviewer would, instead of jumping to an unrelated topic.

Candidate profile:
Skills: {skills}
Projects: {projects}
Career interest: {career_interest}

{job_context}

{resume_context}

Conversation so far (empty if this is the first question):
{formatted_history}

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "question_text": "<the next question>",
  "question_type": "<one of: hr, technical, resume, project>"
}}

If the conversation so far is empty, start with an opening question like "Tell me about yourself."
Ask no more than one question. Keep it concise, like a real interviewer would speak.
"""

# Per-mode instructions injected into {type_instruction} above. "mixed" (the default) keeps the original
# behavior of blending all question types naturally across the interview.
INTERVIEW_TYPE_INSTRUCTIONS = {
    "mixed": "Mix HR, technical, resume-based, and project-based questions naturally across the interview.",
    "hr": "Focus ONLY on HR and behavioral questions - motivation, teamwork, strengths/weaknesses, conflict "
          "handling, career goals, why this role/company. Do NOT ask technical, coding, or deep project questions.",
    "project": "Focus ONLY on the candidate's projects (from their profile) - architecture, technical decisions, "
               "challenges faced, what they'd improve, their specific role and contributions. Go deep on ONE "
               "project at a time before moving to another, like a real technical interviewer probing depth.",
    "jd": "Focus ONLY on the target job's requirements (from the job context below) - ask about the specific "
          "skills, tools, and experience the job description asks for, and how the candidate's background fits "
          "or where the gaps are. If the candidate lacks a required skill, ask how they'd approach learning it.",
    "resume": "Focus ONLY on the candidate's resume content (skills, certifications, and profile data below) - "
              "ask them to elaborate on specific line items, justify claims, and explain listed skills in depth.",
}


def _get_type_instruction(interview_type: str) -> str:
    return INTERVIEW_TYPE_INSTRUCTIONS.get(interview_type, INTERVIEW_TYPE_INSTRUCTIONS["mixed"])

INTERVIEW_EVALUATION_PROMPT = """Evaluate this completed mock placement interview transcript for a college student.

Candidate profile:
Skills: {skills}
Career interest: {career_interest}

{job_context}

Full transcript (question and answer pairs):
{formatted_history}

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "overall_score": <integer 0-100>,
  "technical_score": <integer 0-100>,
  "resume_score": <integer 0-100>,
  "project_score": <integer 0-100>,
  "communication_score": <integer 0-100>,
  "strong_areas": [<up to 5 short strings>],
  "needs_preparation": [<up to 5 short strings>],
  "question_feedback": [
    {{
      "question": "<question>",
      "answer": "<candidate's answer, exactly as given>",
      "mistakes": [<specific mistakes found in THIS answer - factual errors, missed key points, grammar/phrasing
        issues, vagueness, etc. For each mistake, state clearly WHAT was wrong and WHY it's a problem (e.g.
        "Said 'a Docker is used for...' - grammar error, should be 'Docker is used for...'" or "Claimed O(n) time
        complexity but the described approach is actually O(n^2) because of the nested loop". Empty list if the
        answer had no real issues.>],
      "ideal_answer": "<a short, strong, interview-winning model answer to this exact question, grounded in the
        candidate's real skills/projects where relevant - 2-4 sentences, confident and concise, not generic>",
      "feedback": "<1-2 sentence overall verdict on this specific answer>"
    }}
  ],
  "summary": "<3-4 sentence overall assessment>"
}}

Include one question_feedback entry per question asked in the transcript. Be specific and concrete in "mistakes" -
point to the exact part of their answer that was wrong and explain the correct reasoning, don't just say
"needs improvement". If an answer was genuinely strong with no real issues, mistakes should be an empty list.
"""


def _format_history(history: list) -> str:
    if not history:
        return "(none yet - this is the start of the interview)"
    lines = []
    for turn in history:
        lines.append(f"Q ({turn['question_type']}): {turn['question']}")
        if turn.get("answer"):
            lines.append(f"A: {turn['answer']}")
    return "\n".join(lines)


def generate_next_interview_question(
    skills: list, projects: list, career_interest: str, job_context: str, resume_context: str, history: list,
    interview_type: str = "mixed",
) -> dict:
    # Uses Groq: this gets called once per question (many times per interview), which was hitting
    # Gemini's stricter free-tier rate limit. Evaluation (called once per interview) stays on Gemini.
    response = _generate_with_retry(
        NEXT_QUESTION_PROMPT.format(
            skills=", ".join(skills) if skills else "not specified",
            projects=json.dumps(projects) if projects else "not specified",
            career_interest=career_interest or "not specified",
            job_context=job_context,
            resume_context=resume_context,
            formatted_history=_format_history(history),
            type_instruction=_get_type_instruction(interview_type),
    ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def evaluate_interview(skills: list, career_interest: str, job_context: str, history: list) -> dict:
    # Uses Gemini instead of Groq for stronger reasoning on scoring and mistake analysis
    response = _generate_with_retry_gemini(
        INTERVIEW_EVALUATION_PROMPT.format(
            skills=", ".join(skills) if skills else "not specified",
            career_interest=career_interest or "not specified",
            job_context=job_context,
            formatted_history=_format_history(history),
    ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


SUGGESTED_ANSWER_PROMPT = """A college student is in a mock placement interview and wants a hint before answering this
question themselves - NOT a full answer to read out, just guidance on what to cover.

Candidate profile:
Skills: {skills}
Projects: {projects}
Career interest: {career_interest}

Job context: {job_context}

The question asked: {question}
Question type: {question_type}

CRITICAL: First figure out what this SPECIFIC question is actually asking for, then give key points that match
it - do not default to talking about projects or technical skills unless the question genuinely calls for that.

Examples of matching points to the actual question:
- "Tell me about yourself" / similar opener -> points should be: name, educational background/branch, a brief
  mention of career interest/goal, maybe one standout skill area - a well-rounded self-introduction, NOT a
  project deep-dive.
- "Why do you want this role/company?" -> points about motivation, alignment between their interests and the
  role, what draws them to it - not a skills list.
- "Walk me through project X" / technical deep-dive questions -> THEN it's appropriate to cover architecture,
  technical decisions, challenges, their specific contribution.
- Behavioral questions ("tell me about a time you...") -> points should follow a situation/action/result shape
  relevant to what's actually in their profile.

Give 3-5 short key points the student should touch on, matched to the question type above, grounded in their
actual profile data where relevant. Each point should be a brief phrase (3-8 words) - a reminder of WHAT to
mention, not a script. The student forms their own answer in their own words.

Use SIMPLE, EVERYDAY language - no fancy vocabulary or corporate jargon like "leverage" or "spearheaded".

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "key_points": [<3-5 short phrases, each a thing to mention>]
}}
"""


def generate_suggested_answer(
    skills: list, projects: list, career_interest: str, job_context: str, question: str, question_type: str
) -> list:
    response = _generate_with_retry(
        SUGGESTED_ANSWER_PROMPT.format(
            skills=", ".join(skills) if skills else "not specified",
            projects=json.dumps(projects) if projects else "not specified",
            career_interest=career_interest or "not specified",
            job_context=job_context,
            question=question,
            question_type=question_type,
        ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        parsed = json.loads(raw_text)
        return parsed["key_points"]
    except (json.JSONDecodeError, KeyError):
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


GRAMMAR_CHECK_PROMPT = """Check this interview answer for grammar mistakes or awkward/unclear phrasing (fluency
issues). This is spoken interview language, so minor casualness is fine - only flag genuine errors or phrasing
that would sound unclear or incorrect to a listener.

Answer to check: {answer}

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "has_issues": <true or false>,
  "corrected_text": "<the answer rewritten with grammar/fluency fixed, preserving the original meaning and content - same as input if has_issues is false>",
  "note": "<if has_issues is true, a brief 1-sentence note on what was fixed, e.g. 'Fixed subject-verb agreement and a run-on sentence.' Empty string if has_issues is false>"
}}
"""


def check_answer_grammar(answer: str) -> dict:
    if not answer or not answer.strip():
        return {"has_issues": False, "corrected_text": answer, "note": ""}

    response = _generate_with_retry(
        GRAMMAR_CHECK_PROMPT.format(answer=answer),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        # If the grammar check itself fails, don't block the interview - just skip the correction
        return {"has_issues": False, "corrected_text": answer, "note": ""}


APTITUDE_QUESTION_PROMPT = """You are creating an aptitude test practice question for a college student preparing for
placement exams (like TCS NQT, Infosys, Amazon aptitude rounds).

Generate ONE multiple-choice question on the topic "{topic}" at "{difficulty}" difficulty.

{topic_specific_instruction}

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "question_text": "<the question>",
  "options": ["<option A>", "<option B>", "<option C>", "<option D>"],
  "correct_answer": "<must exactly match one of the 4 options above, character-for-character>",
  "explanation": "<clear step-by-step explanation of how to arrive at the correct answer>"
}}

Exactly 4 options. Make the wrong options plausible (common mistakes), not obviously wrong.

FORMATTING RULE: write all numbers as PLAIN TEXT only - e.g. "120", "15%", "3.5 km/h". NEVER wrap numbers in
dollar signs or LaTeX math notation (do NOT write "$120$", "$15\\%$", "\\(120\\)", etc.) even for equations -
spell out simple math in plain words instead, e.g. "twice the original value" or "x + 5 = 20". This is a plain
text field, not a place that renders LaTeX or Markdown.
"""

DATA_INTERPRETATION_INSTRUCTION = """MANDATORY: this question MUST include an actual data table inside "question_text",
before the question itself. Build the table using this exact plain-text style (pipe-separated, one row per
line, inside the question_text string with \\n for line breaks):

Sales figures for a company (in units):
Month | Product A | Product B | Product C
Jan | 120 | 90 | 60
Feb | 140 | 85 | 70
Mar | 130 | 100 | 75

Then ask a specific question that requires reading values FROM this table (e.g. "What was the total sales of
Product B over the three months?" or "By what percent did Product A sales grow from Jan to Mar?"). Invent
realistic numbers appropriate to the difficulty level. Do not skip the table - a Data Interpretation question
without a table is invalid."""

VISUAL_TOPIC_INSTRUCTION = """This topic is normally visual, but since there is no image support here, describe the
shapes, positions, or pattern precisely in words so the question is fully solvable from text alone (e.g. for
Cubes and Dice: describe each face's value/color in a sentence; for Figure Series: describe each figure in the
sequence in words)."""

DEFAULT_TOPIC_INSTRUCTION = ""


def _strip_latex_math(text: str) -> str:
    """
    Safety net in case the model still wraps numbers in LaTeX math notation despite the prompt
    instruction not to. Strips $...$, \\(...\\), and \\[...\\] wrappers, keeping the inner content,
    and removes stray backslash-escapes like \\% -> %.
    """
    if not text:
        return text
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = re.sub(r"\\\((.+?)\\\)", r"\1", text)
    text = re.sub(r"\\\[(.+?)\\\]", r"\1", text)
    text = text.replace("\\%", "%").replace("\\times", "x").replace("\\div", "/")
    return text


def generate_aptitude_question(topic: str, difficulty: str) -> dict:
    if topic.strip().lower() == "data interpretation":
        topic_instruction = DATA_INTERPRETATION_INSTRUCTION
    elif topic.strip().lower() in ("figure series", "cubes and dice"):
        topic_instruction = VISUAL_TOPIC_INSTRUCTION
    else:
        topic_instruction = DEFAULT_TOPIC_INSTRUCTION

    result = None
    # For Data Interpretation, retry once if the model skips the table despite instructions -
    # a DI question without a table isn't usable, so it's worth one extra attempt.
    max_attempts = 2 if topic.strip().lower() == "data interpretation" else 1

    for attempt in range(max_attempts):
        response = _generate_with_retry(
            APTITUDE_QUESTION_PROMPT.format(
                topic=topic, difficulty=difficulty, topic_specific_instruction=topic_instruction
            ),
        )
        raw_text = (response or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.startswith("json"):
                raw_text = raw_text[4:].strip()

        try:
            result = json.loads(raw_text)
        except json.JSONDecodeError:
            raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")

        if topic.strip().lower() == "data interpretation":
            # A real table has a "|" separator and multiple lines - quick sanity check
            question_text = result.get("question_text", "")
            has_table = "|" in question_text and question_text.count("\n") >= 2
            if has_table or attempt == max_attempts - 1:
                break
        else:
            break

    # Clean up any LaTeX notation that slipped through despite the prompt instruction
    result["question_text"] = _strip_latex_math(result.get("question_text", ""))
    result["options"] = [_strip_latex_math(o) for o in result.get("options", [])]
    result["correct_answer"] = _strip_latex_math(result.get("correct_answer", ""))
    result["explanation"] = _strip_latex_math(result.get("explanation", ""))
    return result


RESUME_GENERATION_PROMPT = """You are an expert resume writer creating a brand-new ATS-friendly resume for a college student,
built entirely from their profile data below. Do NOT invent any experience, skills, or achievements not present
in the profile - only organize, phrase, and present what's genuinely there in the strongest possible way.

Student profile:
{profile}

Target job (if any):
{job_context}

Write a complete, well-structured resume in plain text following this EXACT structure:

1. HEADER (first lines): Full name on its own line, then a single line with contact details separated by " | " -
   include phone, email, LinkedIn URL, and GitHub URL, but ONLY the ones actually present in the profile data.
   Skip any that are missing - do not write placeholders like "[Add phone]" or "N/A".
2. SUMMARY: 2-3 sentences.
3. SKILLS: group into logical categories based on what the skills actually are, each on its own line as
   "Category: skill, skill, skill" - for example "Languages: Python, SQL", "AI/ML: Machine Learning, NLP,
   Prompt Engineering", "Libraries & Frameworks: FastAPI, Pandas, Scikit-learn", "Databases: SQLite, MySQL",
   "Tools: Git, VS Code". Infer sensible category names yourself based on the actual skills listed in the
   profile - don't force categories that don't fit. Only include categories that have at least one skill.
4. PROJECTS: each project gets a title line, then a "Technologies: <tech stack, comma-separated>" line using
   the project's tech_stack data, then 1-3 bullet points starting with strong action verbs describing what was
   built and its impact. Always include the Technologies line when tech_stack data exists for that project.
5. EXPERIENCE (only if internships are present in profile - use "EXPERIENCE" as the section header even though
   the underlying data is called "internships"): each with role/company/duration line and 1-3 bullet points
   starting with strong action verbs, describing responsibilities and impact.
6. ACHIEVEMENTS (only if present in profile): one bullet per achievement, exactly as listed - these are things
   like hackathon wins, competition rankings, scholarships, notable recognitions. Do not merge into other
   sections; give them their own clearly-labeled section since achievements are what make a candidate stand out.
7. CERTIFICATIONS (only if present in profile): name, issuer, year.
8. EDUCATION: this section is MANDATORY and must ALWAYS be included, even if some fields are missing - every
   student has at least a branch/degree in progress. Build it from the "branch", "graduation_year", and "cgpa"
   profile fields, e.g. "Bachelor of Technology in <expand the branch, e.g. Artificial Intelligence & Machine
   Learning (AIML)>" followed by "Expected Graduation Year: <year>" and "CGPA: <cgpa>" on separate lines, or
   whichever of those three fields are actually present in the profile.

Quantify achievements only where the profile data already implies a number or measurable outcome - don't
fabricate metrics. For EXPERIENCE, ACHIEVEMENTS, and CERTIFICATIONS only (not Education, which is always
included): omit the section entirely if the student has no data for it, rather than writing "N/A" or "None".

Use ONLY plain ASCII punctuation: a regular hyphen "-" for all dashes and ranges (never a special Unicode
en-dash, em-dash, or non-breaking hyphen), straight quotes ' and " (never curly/smart quotes), and a plain "..."
for ellipsis. This text must render correctly in basic PDF fonts that don't support extended Unicode.

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "resume_text": "<the complete resume as plain text with section headers>"
}}
"""


ROADMAP_PROMPT = """Create a placement preparation roadmap for a college student.

Student profile:
{profile}

Target job (if any):
{job_context}

Skills the student is missing for this target (if any): {missing_skills}

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "title": "<short roadmap title, e.g. 'ML Engineer Placement Prep - 6 Week Plan'>",
  "weeks": [
    {{
      "week_number": <int starting at 1>,
      "focus_area": "<short theme for the week, e.g. 'DSA Fundamentals' or 'Docker & Deployment'>",
      "tasks": [<3-5 short, concrete task strings for that week>]
    }}
  ]
}}

Create 4-6 weeks. Prioritize the student's missing skills early, and build toward mock interview readiness
and resume/aptitude polish in later weeks. Be concrete and realistic for a student with limited daily study time.
"""

DAILY_PLAN_PROMPT = """Create TODAY's study plan for a college student preparing for placements, adjusted based on
their recent performance.

Student profile:
{profile}

Current roadmap context (if any): {roadmap_context}

Recent performance signals:
{performance_summary}

Yesterday's plan and what they completed (if available):
{yesterday_summary}

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "tasks": [
    {{"title": "<short task title>", "task_type": "<one of: aptitude, coding, resume, interview, learning, other>", "duration_mins": <int>}}
  ],
  "performance_note": "<1-2 sentence note explaining how today's plan was adjusted based on recent performance, written directly to the student, encouraging tone>"
}}

Include 3-6 tasks. If performance signals show a weak area (e.g. low interview score, incomplete tasks yesterday),
adjust today's plan to reinforce that area rather than just repeating the roadmap verbatim. If yesterday's tasks
were mostly completed and scores are trending up, slightly increase difficulty or introduce a new topic.
"""


def generate_roadmap(profile: dict, job_context: str, missing_skills: list) -> dict:
    response = _generate_with_retry(
        ROADMAP_PROMPT.format(
            profile=json.dumps(profile),
            job_context=job_context or "No specific job selected - general software/tech placement prep.",
            missing_skills=", ".join(missing_skills) if missing_skills else "none identified",
        ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def generate_daily_plan(profile: dict, roadmap_context: str, performance_summary: str, yesterday_summary: str) -> dict:
    response = _generate_with_retry(
        DAILY_PLAN_PROMPT.format(
            profile=json.dumps(profile),
            roadmap_context=roadmap_context or "No roadmap generated yet - use general placement prep priorities.",
            performance_summary=performance_summary or "No performance history yet.",
            yesterday_summary=yesterday_summary or "No previous day's plan available.",
        ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def generate_resume_from_profile(profile: dict, job_context: str) -> dict:
    response = _generate_with_retry(
        RESUME_GENERATION_PROMPT.format(
            profile=json.dumps(profile),
            job_context=job_context or "No specific job selected - write a general software/tech resume.",
        ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def generate_skill_prep_batch(skills: list, role: str) -> list:
    """Generates prep content for ALL missing skills in a single AI call, to stay within free-tier rate limits."""
    if not skills:
        return []

    # Uses Gemini instead of Groq for more reliable skill-gap prep content
    response = _generate_with_retry_gemini(
        SKILL_PREP_PROMPT.format(role=role or "the target role", skills_list=", ".join(skills)),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        parsed = json.loads(raw_text)
        return parsed.get("prep_topics", [])
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def extract_job_requirements(description: str) -> dict:
    if not description or not description.strip():
        raise ValueError("Job description is empty, cannot extract requirements")

    response = _generate_with_retry(
        JD_EXTRACTION_PROMPT.format(description=description[:4000]),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def tailor_resume_for_job(resume_text: str, job_description: str) -> dict:
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty, cannot tailor")
    if not job_description or not job_description.strip():
        raise ValueError("Job description is empty, cannot tailor")

    response = _generate_with_retry(
        RESUME_TAILOR_PROMPT.format(
            job_description=job_description[:4000],
            resume_text=resume_text[:8000],
    ),
    )

    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def match_resume_to_job(resume_text: str, job_description: str) -> dict:
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty, cannot match")
    if not job_description or not job_description.strip():
        raise ValueError("Job description is empty, cannot match")

    response = _generate_with_retry(
        JOB_MATCH_PROMPT.format(
            job_description=job_description[:4000],
            resume_text=resume_text[:8000],
    ),
    )

    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


def analyze_resume(resume_text: str) -> dict:
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty, cannot analyze")

    # truncate to ~8000 chars to keep prompt size reasonable; resumes are short documents anyway
    response = _generate_with_retry(
        ATS_ANALYSIS_PROMPT.format(resume_text=resume_text[:8000]),
    )

    raw_text = (response or "").strip()

    # Model is instructed to return only JSON, but strip code fences just in case
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")


IMPROVE_FOR_ATS_PROMPT = """You are an expert resume writer fixing a resume's ATS (Applicant Tracking System)
compatibility issues, based on an analysis that was just run on it.

Original resume text:
---
{resume_text}
---

ATS analysis findings to fix:
Weaknesses: {weaknesses}
Missing sections: {missing_sections}
Keyword suggestions: {keyword_suggestions}
Formatting issues: {formatting_issues}

Rewrite the resume to fix these specific issues:
- Fix each formatting issue (e.g. reformat inconsistent bullets, remove elements that don't parse well in ATS
  systems, fix awkward spacing/structure).
- Add any genuinely missing standard sections (Summary, Skills, Projects, Education, etc.) using ONLY information
  already present elsewhere in the resume - do not invent new experience, skills, or projects.
- NEVER add a section header that has no real content to put under it. Do NOT write "None reported", "N/A",
  "Not applicable", or any placeholder text under a heading. If a section like Leadership, Awards, or
  Extracurricular Activities has no genuine supporting data anywhere in the original resume, do NOT add that
  section at all - leaving it out entirely is correct; adding it empty is not.
- Naturally work in the suggested keywords ONLY where they truthfully describe something already in the resume
  (e.g. if "REST APIs" is suggested and the resume already describes building an API, use that exact term) - do
  NOT claim skills or technologies not evidenced anywhere in the original resume.
- Address the noted weaknesses by rephrasing for stronger, more specific, more quantifiable language where the
  underlying facts already support it.
- Keep the output as clean, single-column, plain-text ATS-friendly format: no tables, no columns, no graphics,
  no special characters beyond standard bullets and dashes.
- Use ONLY plain ASCII punctuation: a regular hyphen "-" for all dashes and ranges (never a special Unicode
  en-dash, em-dash, or non-breaking hyphen), straight quotes ' and " (never curly/smart quotes), and a plain "..."
  for ellipsis. This text must render correctly in basic PDF fonts that don't support extended Unicode.
- If there's a Skills section, group it into logical categories on separate lines (e.g. "Languages: Python,
  SQL", "Frameworks: FastAPI, Flask", "Databases: SQLite, MySQL") rather than one long comma-separated list -
  infer sensible categories from the actual skills present, only using categories that have at least one skill.
- If any project already has a "Technologies:" line, keep it; if a project is missing one but its description
  clearly names specific technologies, add a "Technologies:" line listing them.

Return ONLY a JSON object (no markdown, no preamble, no code fences) with this exact shape:
{{
  "improved_resume_text": "<the full rewritten resume as plain text with section headers>",
  "changes_summary": [<up to 6 short strings describing what was fixed and why, e.g. 'Added missing Skills section using technologies mentioned in project descriptions'>]
}}
"""


def improve_resume_for_ats(resume_text: str, analysis: dict) -> dict:
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text is empty, cannot improve")

    response = _generate_with_retry(
        IMPROVE_FOR_ATS_PROMPT.format(
            resume_text=resume_text[:8000],
            weaknesses=json.dumps(analysis.get("weaknesses", [])),
            missing_sections=json.dumps(analysis.get("missing_sections", [])),
            keyword_suggestions=json.dumps(analysis.get("keyword_suggestions", [])),
            formatting_issues=json.dumps(analysis.get("formatting_issues", [])),
        ),
    )
    raw_text = (response or "").strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        raise ValueError(f"AI response was not valid JSON: {raw_text[:200]}")