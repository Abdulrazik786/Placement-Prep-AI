import os
import shutil
from datetime import datetime, timedelta

import io

from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from sqlalchemy.sql import func
from pydantic import BaseModel, EmailStr
from typing import Optional, List
from pypdf import PdfReader

import models
from database import engine, get_db
from auth import hash_password, verify_password, create_access_token, decode_access_token
from ai_service import (
    analyze_resume,
    match_resume_to_job,
    tailor_resume_for_job,
    extract_job_requirements,
    generate_skill_prep_batch,
    generate_next_interview_question,
    evaluate_interview,
    generate_resume_from_profile,
    generate_roadmap,
    generate_daily_plan,
    match_skills_semantically,
    generate_suggested_answer,
    generate_aptitude_question,
    improve_resume_for_ats,
    check_answer_grammar,
)
from resume_export import build_docx, build_pdf

# Folder where uploaded resume files get saved
UPLOAD_DIR = "uploaded_resumes"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Creates the SQLite tables based on models.py, if they don't already exist
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="Placement Prep API")

# Allows the Next.js frontend (running on a different port) to make requests to this API.
# Without this, browsers block the requests entirely due to CORS policy.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # your frontend's dev server address
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allows the frontend (a plain HTML file, opened directly or served separately) to call this API.
# Wide open for local development - tighten this to specific origins before real deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # we use Bearer tokens, not cookies, so credentials mode isn't needed
    allow_methods=["*"],
    allow_headers=["*"],
)

# Tells FastAPI where clients should send username/password to get a token (used by /docs UI too)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")


# ---- Pydantic schemas (what the API accepts/returns) ----
class UserCreate(BaseModel):
    email: EmailStr
    password: str
    name: Optional[str] = None
    branch: Optional[str] = None
    graduation_year: Optional[int] = None
    cgpa: Optional[float] = None


class ProjectItem(BaseModel):
    title: str
    description: str
    tech_stack: List[str] = []


class CertificationItem(BaseModel):
    name: str
    issuer: Optional[str] = None
    year: Optional[int] = None


class InternshipItem(BaseModel):
    role: str
    company: str
    duration: Optional[str] = None
    description: Optional[str] = None


class ProfileUpdate(BaseModel):
    # All optional - student can update just one part of their profile at a time
    name: Optional[str] = None
    skills: Optional[List[str]] = None
    projects: Optional[List[ProjectItem]] = None
    certifications: Optional[List[CertificationItem]] = None
    internships: Optional[List[InternshipItem]] = None
    achievements: Optional[List[str]] = None
    career_interest: Optional[str] = None
    phone: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    branch: Optional[str] = None
    graduation_year: Optional[int] = None
    cgpa: Optional[float] = None


class UserOut(BaseModel):
    id: int
    email: str
    name: Optional[str]
    branch: Optional[str]
    graduation_year: Optional[int]
    cgpa: Optional[float]
    skills: List[str]
    projects: List[dict]
    certifications: List[dict]
    internships: List[dict]
    achievements: List[str]
    career_interest: Optional[str]
    phone: Optional[str]
    linkedin_url: Optional[str]
    github_url: Optional[str]

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    token_type: str


class CompanyCreate(BaseModel):
    name: str
    min_cgpa: Optional[float] = None
    max_backlogs_allowed: Optional[int] = None
    allowed_branches: List[str] = []  # e.g. ["CSE", "AIML", "IT"], empty list = all branches allowed


class CompanyOut(BaseModel):
    id: int
    name: str
    min_cgpa: Optional[float]
    max_backlogs_allowed: Optional[int]
    allowed_branches: List[str]

    class Config:
        from_attributes = True


class ResumeOut(BaseModel):
    id: int
    filename: str
    uploaded_at: datetime
    extracted_text: Optional[str]

    class Config:
        from_attributes = True


class ResumeAnalysisOut(BaseModel):
    ats_score: int
    strengths: List[str]
    weaknesses: List[str]
    missing_sections: List[str]
    keyword_suggestions: List[str]
    formatting_issues: List[str]
    summary: str


class ImprovedResumeOut(BaseModel):
    id: int
    resume_text: str
    changes_summary: List[str]
    ats_score_before: int
    ats_score_after: int
    created_at: datetime

    class Config:
        from_attributes = True


class ResumeTextUpdate(BaseModel):
    resume_text: str


class JobPostingCreate(BaseModel):
    title: str
    company_name: str
    description: str
    required_skills: Optional[List[str]] = None  # if not given, AI extracts these from the description


class JobPostingOut(BaseModel):
    id: int
    title: str
    company_name: str
    description: str
    role: Optional[str]
    required_skills: List[str]
    experience_summary: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class JobMatchOut(BaseModel):
    match_score: int
    matching_skills: List[str]
    missing_skills: List[str]
    recommendation: str


class TailoredResumeOut(BaseModel):
    id: int
    tailored_text: str
    changes_summary: List[str]
    created_at: datetime

    class Config:
        from_attributes = True


class SkillPrepTopic(BaseModel):
    skill: str
    why_needed: str
    key_concepts: List[str]


class SkillGapOut(BaseModel):
    job_title: str
    role: Optional[str]
    matching_skills: List[str]
    missing_skills: List[str]
    prep_topics: List[SkillPrepTopic]


class InterviewStartRequest(BaseModel):
    job_id: Optional[int] = None
    resume_id: Optional[int] = None
    interview_type: str = "mixed"  # "mixed", "hr", "project", "jd", "resume"


class InterviewQuestionOut(BaseModel):
    session_id: int
    question_text: str
    question_type: str
    status: str
    interview_type: str = "mixed"
    previous_answer_correction: Optional[str] = None
    previous_answer_correction_note: Optional[str] = None


class InterviewAnswerRequest(BaseModel):
    answer: str
    end_interview: bool = False  # set True to end the interview instead of getting another question


class InterviewMessageOut(BaseModel):
    sender: str
    question_type: Optional[str]
    content: str

    class Config:
        from_attributes = True


class InterviewSessionOut(BaseModel):
    id: int
    status: str
    created_at: datetime
    completed_at: Optional[datetime]
    messages: List[InterviewMessageOut]

    class Config:
        from_attributes = True


class InterviewQuestionFeedback(BaseModel):
    question: str
    answer: str
    mistakes: List[str] = []
    ideal_answer: str = ""
    feedback: str


class InterviewEvaluationOut(BaseModel):
    overall_score: int
    technical_score: int
    resume_score: int
    project_score: int
    communication_score: int
    strong_areas: List[str]
    needs_preparation: List[str]
    question_feedback: List[InterviewQuestionFeedback]
    summary: str

    class Config:
        from_attributes = True


class GenerateResumeRequest(BaseModel):
    job_id: Optional[int] = None


class GeneratedResumeOut(BaseModel):
    id: int
    resume_text: str
    created_at: datetime

    class Config:
        from_attributes = True


class ScoreTrendPoint(BaseModel):
    date: datetime
    score: int


class DashboardOut(BaseModel):
    # Profile completeness
    skills_count: int
    projects_count: int
    certifications_count: int
    internships_count: int
    profile_complete: bool

    # Resume / ATS
    resumes_uploaded: int
    latest_ats_score: Optional[int]
    ats_score_trend: List[ScoreTrendPoint]

    # Resume generation activity
    generated_resumes_count: int
    tailored_resumes_count: int

    # Interviews
    interviews_completed: int
    interviews_in_progress: int
    latest_interview_score: Optional[int]
    interview_score_trend: List[ScoreTrendPoint]

    # Eligibility
    companies_checked: int
    companies_eligible: int


class RoadmapGenerateRequest(BaseModel):
    job_id: Optional[int] = None


class RoadmapWeek(BaseModel):
    week_number: int
    focus_area: str
    tasks: List[str]


class RoadmapOut(BaseModel):
    id: int
    title: str
    weeks: List[RoadmapWeek]
    created_at: datetime

    class Config:
        from_attributes = True


class DailyTask(BaseModel):
    title: str
    task_type: str
    duration_mins: int
    done: bool = False


class DailyPlanOut(BaseModel):
    id: int
    date: datetime
    tasks: List[DailyTask]
    performance_note: Optional[str]

    class Config:
        from_attributes = True


class CompleteTasksRequest(BaseModel):
    completed_task_indices: List[int]  # indices into the tasks list that the student marked done


class AptitudeQuestionRequest(BaseModel):
    topic: str = "percentages"
    difficulty: str = "easy"


class AptitudeQuestionOut(BaseModel):
    id: int
    topic: str
    difficulty: str
    question_text: str
    options: List[str]
    # correct_answer and explanation deliberately excluded so students can't see the answer upfront

    class Config:
        from_attributes = True


class AptitudeAnswerRequest(BaseModel):
    selected_answer: str


class AptitudeAnswerResult(BaseModel):
    is_correct: bool
    correct_answer: str
    explanation: str


class AptitudeAttemptOut(BaseModel):
    id: int
    question_text: str
    topic: str
    difficulty: str
    options: List[str]
    selected_answer: str
    correct_answer: str
    is_correct: bool
    explanation: str
    created_at: datetime


class EligibilityResult(BaseModel):
    company: CompanyOut
    eligible: bool
    reasons: List[str]  # explains why not eligible, empty if eligible


# ---- Auth dependency: figures out which user is making the request from their token ----
def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    payload = decode_access_token(token)
    if payload is None:
        raise credentials_exception

    user_id = payload.get("sub")
    if user_id is None:
        raise credentials_exception

    user = db.query(models.User).filter(models.User.id == int(user_id)).first()
    if user is None:
        raise credentials_exception
    return user


# ---- Eligibility logic (kept as a plain function so it's easy to test/reuse) ----
def check_eligibility(user: models.User, company: models.Company) -> EligibilityResult:
    reasons = []

    if company.min_cgpa is not None:
        if user.cgpa is None:
            reasons.append("Your CGPA is not set on your profile")
        elif user.cgpa < company.min_cgpa:
            reasons.append(f"CGPA {user.cgpa} is below the required {company.min_cgpa}")

    if company.max_backlogs_allowed is not None and user.backlogs > company.max_backlogs_allowed:
        reasons.append(f"You have {user.backlogs} backlog(s), max allowed is {company.max_backlogs_allowed}")

    if company.allowed_branches:  # empty list means "all branches allowed", so only check if it's non-empty
        if not user.branch or user.branch.upper() not in [b.upper() for b in company.allowed_branches]:
            reasons.append(f"Branch '{user.branch}' is not in the allowed list: {company.allowed_branches}")

    return EligibilityResult(company=company, eligible=(len(reasons) == 0), reasons=reasons)


def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def build_qa_history(messages: list) -> list:
    """Pairs up interviewer questions with the candidate's following answer, for feeding back into the AI."""
    history = []
    pending = None
    for m in messages:
        if m.sender == "interviewer":
            if pending:
                history.append(pending)
            pending = {"question_type": m.question_type, "question": m.content, "answer": None}
        elif m.sender == "candidate" and pending:
            pending["answer"] = m.content
    if pending:
        history.append(pending)
    return history


def build_job_context(job: Optional[models.JobPosting]) -> str:
    if not job:
        return "No specific job selected - conduct a general software/tech placement interview."
    return (
        f"Target role: {job.role or job.title} at {job.company_name}\n"
        f"Job description: {job.description[:1000]}\n"
        f"Required skills: {', '.join(job.required_skills) if job.required_skills else 'not specified'}"
    )


def build_resume_context(resume: Optional[models.Resume]) -> str:
    if not resume or not resume.extracted_text:
        return "No resume provided for this interview."
    return f"Candidate's resume:\n{resume.extracted_text[:2000]}"


# ---- Routes ----
@app.get("/")
def health_check():
    return {"status": "ok", "message": "Placement Prep API is running"}


@app.post("/users", response_model=UserOut)
def create_user(user: UserCreate, db: Session = Depends(get_db)):
    existing = db.query(models.User).filter(models.User.email == user.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")

    new_user = models.User(
        email=user.email,
        hashed_password=hash_password(user.password),
        name=user.name,
        branch=user.branch,
        graduation_year=user.graduation_year,
        cgpa=user.cgpa,
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user


@app.post("/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.email == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(data={"sub": str(user.id)})
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/users/{user_id}", response_model=UserOut)
def get_user(user_id: int, db: Session = Depends(get_db)):
    user = db.query(models.User).filter(models.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@app.get("/me", response_model=UserOut)
def read_current_user(current_user: models.User = Depends(get_current_user)):
    return current_user


@app.put("/me/profile", response_model=UserOut)
def update_my_profile(
    profile: ProfileUpdate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Only overwrite fields that were actually provided - lets the student update
    # e.g. just skills, without wiping out their existing projects
    if profile.name is not None:
        current_user.name = profile.name
    if profile.skills is not None:
        current_user.skills = profile.skills
    if profile.projects is not None:
        current_user.projects = [p.dict() for p in profile.projects]
    if profile.certifications is not None:
        current_user.certifications = [c.dict() for c in profile.certifications]
    if profile.internships is not None:
        current_user.internships = [i.dict() for i in profile.internships]
    if profile.achievements is not None:
        current_user.achievements = profile.achievements
    if profile.career_interest is not None:
        current_user.career_interest = profile.career_interest
    if profile.phone is not None:
        current_user.phone = profile.phone
    if profile.linkedin_url is not None:
        current_user.linkedin_url = profile.linkedin_url
    if profile.github_url is not None:
        current_user.github_url = profile.github_url
    if profile.branch is not None:
        current_user.branch = profile.branch
    if profile.graduation_year is not None:
        current_user.graduation_year = profile.graduation_year
    if profile.cgpa is not None:
        current_user.cgpa = profile.cgpa

    db.commit()
    db.refresh(current_user)
    return current_user


# --- Company endpoints ---
@app.post("/companies", response_model=CompanyOut)
def create_company(company: CompanyCreate, db: Session = Depends(get_db)):
    existing = db.query(models.Company).filter(models.Company.name == company.name).first()
    if existing:
        raise HTTPException(status_code=400, detail="Company already exists")

    new_company = models.Company(
        name=company.name,
        min_cgpa=company.min_cgpa,
        max_backlogs_allowed=company.max_backlogs_allowed,
        allowed_branches=company.allowed_branches,
    )
    db.add(new_company)
    db.commit()
    db.refresh(new_company)
    return new_company


@app.get("/companies", response_model=List[CompanyOut])
def list_companies(db: Session = Depends(get_db)):
    return db.query(models.Company).all()


# --- Resume endpoints ---
@app.post("/resumes", response_model=ResumeOut)
def upload_resume(
    file: UploadFile = File(...),
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported right now")

    saved_filename = f"user{current_user.id}_{file.filename}"
    saved_path = os.path.join(UPLOAD_DIR, saved_filename)
    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        extracted_text = extract_text_from_pdf(saved_path)
    except Exception:
        extracted_text = None

    new_resume = models.Resume(
        user_id=current_user.id,
        filename=file.filename,
        file_path=saved_path,
        extracted_text=extracted_text,
    )
    db.add(new_resume)
    db.commit()
    db.refresh(new_resume)
    return new_resume


@app.get("/resumes", response_model=List[ResumeOut])
def list_my_resumes(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return db.query(models.Resume).filter(models.Resume.user_id == current_user.id).all()


@app.post("/resumes/{resume_id}/analyze", response_model=ResumeAnalysisOut)
def analyze_my_resume(
    resume_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.Resume)
        .filter(models.Resume.id == resume_id, models.Resume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    if not resume.extracted_text:
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted from this resume (it may be a scanned image PDF)",
        )

    try:
        result = analyze_resume(resume.extracted_text)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI analysis failed: {str(e)}")

    # Save the score so the dashboard can show a trend over time
    record = models.ResumeAnalysisRecord(
        user_id=current_user.id,
        resume_id=resume.id,
        ats_score=result["ats_score"],
    )
    db.add(record)
    db.commit()

    return result


@app.post("/resumes/{resume_id}/improve", response_model=ImprovedResumeOut)
def improve_my_resume_for_ats(
    resume_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.Resume)
        .filter(models.Resume.id == resume_id, models.Resume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    if not resume.extracted_text:
        raise HTTPException(status_code=400, detail="No text could be extracted from this resume")

    # Step 1: analyze the current resume to know exactly what needs fixing
    try:
        analysis = analyze_resume(resume.extracted_text)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI analysis failed: {str(e)}")

    ats_score_before = analysis["ats_score"]

    # If it's already a perfect/near-perfect score with nothing flagged, no need to rewrite
    nothing_to_fix = (
        not analysis.get("weaknesses")
        and not analysis.get("missing_sections")
        and not analysis.get("formatting_issues")
    )
    if nothing_to_fix:
        raise HTTPException(
            status_code=400,
            detail=f"No issues found to fix - this resume already scored {ats_score_before}/100 with no flagged problems.",
        )

    # Steps 2-3: rewrite to fix the flagged issues, then re-analyze to confirm they're actually gone.
    # If formatting issues remain after a pass, feed those specific remaining issues back in and try
    # again - up to 3 total attempts - rather than accepting a fix that didn't fully work.
    current_text = resume.extracted_text
    current_analysis = analysis
    improved_text = None
    changes_summary = []
    max_attempts = 3

    for attempt in range(max_attempts):
        try:
            improvement = improve_resume_for_ats(current_text, current_analysis)
        except ValueError as e:
            if improved_text is None:
                raise HTTPException(status_code=502, detail=f"AI improvement failed: {str(e)}")
            break  # keep the best version we already have rather than losing all progress

        improved_text = improvement["improved_resume_text"]
        changes_summary = changes_summary + improvement.get("changes_summary", [])

        try:
            current_analysis = analyze_resume(improved_text)
        except ValueError:
            break  # can't verify further, stop with what we have

        current_text = improved_text
        remaining_formatting_issues = current_analysis.get("formatting_issues", [])
        if not remaining_formatting_issues:
            break  # fully resolved - no need for further attempts

    ats_score_after = current_analysis.get("ats_score", ats_score_before)

    new_improved = models.ImprovedResume(
        user_id=current_user.id,
        original_resume_id=resume.id,
        resume_text=improved_text,
        changes_summary=changes_summary,
        ats_score_before=ats_score_before,
        ats_score_after=ats_score_after,
    )
    db.add(new_improved)
    db.commit()
    db.refresh(new_improved)
    return new_improved


@app.get("/resumes/improved", response_model=List[ImprovedResumeOut])
def list_my_improved_resumes(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(models.ImprovedResume)
        .filter(models.ImprovedResume.user_id == current_user.id)
        .order_by(models.ImprovedResume.created_at.desc())
        .all()
    )


@app.put("/resumes/improved/{improved_id}", response_model=ImprovedResumeOut)
def update_improved_resume(
    improved_id: int,
    update: ResumeTextUpdate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    improved = (
        db.query(models.ImprovedResume)
        .filter(models.ImprovedResume.id == improved_id, models.ImprovedResume.user_id == current_user.id)
        .first()
    )
    if not improved:
        raise HTTPException(status_code=404, detail="Improved resume not found")

    improved.resume_text = update.resume_text
    db.commit()
    db.refresh(improved)
    return improved


@app.get("/resumes/improved/{improved_id}/export")
def export_improved_resume(
    improved_id: int,
    format: str = "pdf",
    template: str = "modern",
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    improved = (
        db.query(models.ImprovedResume)
        .filter(models.ImprovedResume.id == improved_id, models.ImprovedResume.user_id == current_user.id)
        .first()
    )
    if not improved:
        raise HTTPException(status_code=404, detail="Improved resume not found")

    return _export_resume_text(improved.resume_text, format, f"improved_resume_{improved.id}", template)


@app.post("/jobs", response_model=JobPostingOut)
def create_job(job: JobPostingCreate, db: Session = Depends(get_db)):
    # Always run extraction to get "role" and "experience_summary"; only use the AI's
    # required_skills if the caller didn't provide their own list explicitly.
    try:
        extracted = extract_job_requirements(job.description)
    except ValueError:
        extracted = {"role": None, "required_skills": [], "experience_summary": None}

    new_job = models.JobPosting(
        title=job.title,
        company_name=job.company_name,
        description=job.description,
        role=extracted.get("role"),
        required_skills=job.required_skills if job.required_skills is not None else extracted.get("required_skills", []),
        experience_summary=extracted.get("experience_summary"),
    )
    db.add(new_job)
    db.commit()
    db.refresh(new_job)
    return new_job


@app.get("/jobs", response_model=List[JobPostingOut])
def list_jobs(db: Session = Depends(get_db)):
    return db.query(models.JobPosting).order_by(models.JobPosting.created_at.desc()).all()


@app.post("/resumes/{resume_id}/match/{job_id}", response_model=JobMatchOut)
def match_resume_to_job_posting(
    resume_id: int,
    job_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.Resume)
        .filter(models.Resume.id == resume_id, models.Resume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    if not resume.extracted_text:
        raise HTTPException(status_code=400, detail="No text could be extracted from this resume")

    job = db.query(models.JobPosting).filter(models.JobPosting.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job posting not found")

    try:
        result = match_resume_to_job(resume.extracted_text, job.description)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI matching failed: {str(e)}")

    return result


@app.post("/resumes/{resume_id}/tailor/{job_id}", response_model=TailoredResumeOut)
def tailor_my_resume(
    resume_id: int,
    job_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.Resume)
        .filter(models.Resume.id == resume_id, models.Resume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Resume not found")
    if not resume.extracted_text:
        raise HTTPException(status_code=400, detail="No text could be extracted from this resume")

    job = db.query(models.JobPosting).filter(models.JobPosting.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job posting not found")

    try:
        result = tailor_resume_for_job(resume.extracted_text, job.description)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI tailoring failed: {str(e)}")

    new_tailored = models.TailoredResume(
        user_id=current_user.id,
        original_resume_id=resume.id,
        job_posting_id=job.id,
        tailored_text=result["tailored_resume_text"],
        changes_summary=result["changes_summary"],
    )
    db.add(new_tailored)
    db.commit()
    db.refresh(new_tailored)

    return TailoredResumeOut(
        id=new_tailored.id,
        tailored_text=new_tailored.tailored_text,
        changes_summary=new_tailored.changes_summary,
        created_at=new_tailored.created_at,
    )


@app.get("/tailored-resumes", response_model=List[TailoredResumeOut])
def list_my_tailored_resumes(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    results = (
        db.query(models.TailoredResume)
        .filter(models.TailoredResume.user_id == current_user.id)
        .order_by(models.TailoredResume.created_at.desc())
        .all()
    )
    return [
        TailoredResumeOut(
            id=r.id,
            tailored_text=r.tailored_text,
            changes_summary=r.changes_summary,
            created_at=r.created_at,
        )
        for r in results
    ]


@app.get("/jobs/{job_id}/skill-gap", response_model=SkillGapOut)
def get_skill_gap(
    job_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = db.query(models.JobPosting).filter(models.JobPosting.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job posting not found")

    required = job.required_skills or []

    try:
        match_result = match_skills_semantically(current_user.skills or [], required)
        matching = match_result.get("matching_skills", [])
        missing = match_result.get("missing_skills", [])
    except ValueError:
        # Fall back to exact matching if the AI call fails, rather than erroring out entirely
        student_skills_lower = {s.lower().strip() for s in (current_user.skills or [])}
        matching = [s for s in required if s.lower().strip() in student_skills_lower]
        missing = [s for s in required if s.lower().strip() not in student_skills_lower]

    prep_topics = []
    if missing:
        try:
            raw_prep_topics = generate_skill_prep_batch(missing, job.role)
            prep_topics = [
                SkillPrepTopic(
                    skill=p.get("skill", ""),
                    why_needed=p.get("why_needed", ""),
                    key_concepts=p.get("key_concepts", []),
                )
                for p in raw_prep_topics
            ]
        except ValueError:
            # if AI generation fails, return the gap without prep content rather than failing the whole request
            pass

    return SkillGapOut(
        job_title=job.title,
        role=job.role,
        matching_skills=matching,
        missing_skills=missing,
        prep_topics=prep_topics,
    )


@app.post("/interviews/start", response_model=InterviewQuestionOut)
def start_interview(
    request: InterviewStartRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    valid_types = {"mixed", "hr", "project", "jd", "resume"}
    interview_type = request.interview_type if request.interview_type in valid_types else "mixed"

    job = None
    if request.job_id is not None:
        job = db.query(models.JobPosting).filter(models.JobPosting.id == request.job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job posting not found")

    if interview_type == "jd" and not job:
        raise HTTPException(status_code=400, detail="A job must be selected for a JD-based interview")

    resume = None
    if request.resume_id is not None:
        resume = (
            db.query(models.Resume)
            .filter(models.Resume.id == request.resume_id, models.Resume.user_id == current_user.id)
            .first()
        )
        if not resume:
            raise HTTPException(status_code=404, detail="Resume not found")

    session = models.InterviewSession(
        user_id=current_user.id,
        job_posting_id=job.id if job else None,
        resume_id=resume.id if resume else None,
        interview_type=interview_type,
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    try:
        result = generate_next_interview_question(
            skills=current_user.skills or [],
            projects=current_user.projects or [],
            career_interest=current_user.career_interest,
            job_context=build_job_context(job),
            resume_context=build_resume_context(resume),
            history=[],
            interview_type=interview_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI question generation failed: {str(e)}")

    first_message = models.InterviewMessage(
        session_id=session.id,
        sender="interviewer",
        content=result["question_text"],
        question_type=result.get("question_type"),
    )
    db.add(first_message)
    db.commit()

    return InterviewQuestionOut(
        session_id=session.id,
        question_text=result["question_text"],
        question_type=result.get("question_type", "hr"),
        status=session.status,
        interview_type=interview_type,
    )


@app.post("/interviews/{session_id}/respond", response_model=InterviewQuestionOut)
def respond_to_interview(
    session_id: int,
    answer: InterviewAnswerRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.id == session_id, models.InterviewSession.user_id == current_user.id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Interview session not found")
    if session.status == "completed":
        raise HTTPException(status_code=400, detail="This interview has already ended")

    # Save the candidate's answer
    candidate_message = models.InterviewMessage(
        session_id=session.id, sender="candidate", content=answer.answer
    )
    db.add(candidate_message)
    db.commit()

    # Check grammar/fluency and save any correction alongside the message - shown to the
    # student before the next question, so they see the fix in the moment, not just at the end.
    grammar_result = check_answer_grammar(answer.answer)
    if grammar_result.get("has_issues"):
        candidate_message.corrected_text = grammar_result.get("corrected_text")
        candidate_message.correction_note = grammar_result.get("note")
        db.commit()

    # Student explicitly chose to end the interview (the "Done" button) - no more questions generated
    if answer.end_interview:
        session.status = "completed"
        session.completed_at = func.now()
        db.commit()
        return InterviewQuestionOut(
            session_id=session.id,
            question_text="Interview ended. You can now request your evaluation.",
            question_type="hr",
            status="completed",
            interview_type=session.interview_type,
        )

    job = db.query(models.JobPosting).filter(models.JobPosting.id == session.job_posting_id).first() if session.job_posting_id else None
    resume = db.query(models.Resume).filter(models.Resume.id == session.resume_id).first() if session.resume_id else None

    all_messages = (
        db.query(models.InterviewMessage)
        .filter(models.InterviewMessage.session_id == session.id)
        .order_by(models.InterviewMessage.id)
        .all()
    )
    history = build_qa_history(all_messages)

    try:
        result = generate_next_interview_question(
            skills=current_user.skills or [],
            projects=current_user.projects or [],
            career_interest=current_user.career_interest,
            job_context=build_job_context(job),
            resume_context=build_resume_context(resume),
            history=history,
            interview_type=session.interview_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI question generation failed: {str(e)}")

    next_message = models.InterviewMessage(
        session_id=session.id,
        sender="interviewer",
        content=result["question_text"],
        question_type=result.get("question_type"),
    )
    db.add(next_message)
    db.commit()

    return InterviewQuestionOut(
        session_id=session.id,
        question_text=result["question_text"],
        question_type=result.get("question_type", "hr"),
        status=session.status,
        interview_type=session.interview_type,
        previous_answer_correction=candidate_message.corrected_text,
        previous_answer_correction_note=candidate_message.correction_note,
    )


class SuggestedAnswerOut(BaseModel):
    key_points: List[str]


@app.get("/interviews/{session_id}/suggested-answer", response_model=SuggestedAnswerOut)
def get_suggested_answer(
    session_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.id == session_id, models.InterviewSession.user_id == current_user.id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Interview session not found")

    # Find the most recent interviewer question (the one the student is currently facing)
    last_question = (
        db.query(models.InterviewMessage)
        .filter(models.InterviewMessage.session_id == session.id, models.InterviewMessage.sender == "interviewer")
        .order_by(models.InterviewMessage.id.desc())
        .first()
    )
    if not last_question:
        raise HTTPException(status_code=400, detail="No question to suggest an answer for yet")

    job = db.query(models.JobPosting).filter(models.JobPosting.id == session.job_posting_id).first() if session.job_posting_id else None

    try:
        key_points = generate_suggested_answer(
            skills=current_user.skills or [],
            projects=current_user.projects or [],
            career_interest=current_user.career_interest,
            job_context=build_job_context(job),
            question=last_question.content,
            question_type=last_question.question_type or "hr",
        )
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI suggestion failed: {str(e)}")

    return SuggestedAnswerOut(key_points=key_points)


@app.post("/interviews/{session_id}/end", response_model=InterviewSessionOut)
def end_interview(
    session_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.id == session_id, models.InterviewSession.user_id == current_user.id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Interview session not found")

    if session.status != "completed":
        session.status = "completed"
        session.completed_at = func.now()
        db.commit()
        db.refresh(session)

    return session


@app.get("/interviews", response_model=List[InterviewSessionOut])
def list_my_interviews(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.user_id == current_user.id)
        .order_by(models.InterviewSession.created_at.desc())
        .all()
    )


@app.get("/interviews/{session_id}", response_model=InterviewSessionOut)
def get_interview_transcript(
    session_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.id == session_id, models.InterviewSession.user_id == current_user.id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Interview session not found")
    return session


@app.post("/interviews/{session_id}/evaluate", response_model=InterviewEvaluationOut)
def evaluate_my_interview(
    session_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    session = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.id == session_id, models.InterviewSession.user_id == current_user.id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=404, detail="Interview session not found")

    existing_eval = (
        db.query(models.InterviewEvaluation)
        .filter(models.InterviewEvaluation.session_id == session.id)
        .first()
    )
    if existing_eval:
        return existing_eval

    job = db.query(models.JobPosting).filter(models.JobPosting.id == session.job_posting_id).first() if session.job_posting_id else None

    all_messages = (
        db.query(models.InterviewMessage)
        .filter(models.InterviewMessage.session_id == session.id)
        .order_by(models.InterviewMessage.id)
        .all()
    )
    history = build_qa_history(all_messages)
    if not history:
        raise HTTPException(status_code=400, detail="No interview questions/answers found to evaluate")

    try:
        result = evaluate_interview(
            skills=current_user.skills or [],
            career_interest=current_user.career_interest,
            job_context=build_job_context(job),
            history=history,
        )
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI evaluation failed: {str(e)}")

    new_eval = models.InterviewEvaluation(
        session_id=session.id,
        overall_score=result["overall_score"],
        technical_score=result["technical_score"],
        resume_score=result["resume_score"],
        project_score=result["project_score"],
        communication_score=result["communication_score"],
        strong_areas=result.get("strong_areas", []),
        needs_preparation=result.get("needs_preparation", []),
        question_feedback=result.get("question_feedback", []),
        summary=result.get("summary", ""),
    )
    db.add(new_eval)

    session.status = "completed"
    if not session.completed_at:
        session.completed_at = func.now()

    db.commit()
    db.refresh(new_eval)
    return new_eval


@app.post("/resumes/generate", response_model=GeneratedResumeOut)
def generate_new_resume(
    request: GenerateResumeRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = None
    if request.job_id is not None:
        job = db.query(models.JobPosting).filter(models.JobPosting.id == request.job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job posting not found")

    profile = {
        "name": current_user.name,
        "email": current_user.email,
        "phone": current_user.phone,
        "linkedin_url": current_user.linkedin_url,
        "github_url": current_user.github_url,
        "branch": current_user.branch,
        "graduation_year": current_user.graduation_year,
        "cgpa": current_user.cgpa,
        "skills": current_user.skills or [],
        "projects": current_user.projects or [],
        "certifications": current_user.certifications or [],
        "internships": current_user.internships or [],
        "achievements": current_user.achievements or [],
        "career_interest": current_user.career_interest,
    }

    if not profile["skills"] and not profile["projects"]:
        raise HTTPException(
            status_code=400,
            detail="Your profile needs at least some skills or projects before a resume can be generated. Update it via PUT /me/profile first.",
        )

    try:
        result = generate_resume_from_profile(profile, build_job_context(job))
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI resume generation failed: {str(e)}")

    new_resume = models.GeneratedResume(
        user_id=current_user.id,
        job_posting_id=job.id if job else None,
        resume_text=result["resume_text"],
    )
    db.add(new_resume)
    db.commit()
    db.refresh(new_resume)
    return new_resume


@app.get("/resumes/generated", response_model=List[GeneratedResumeOut])
def list_my_generated_resumes(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(models.GeneratedResume)
        .filter(models.GeneratedResume.user_id == current_user.id)
        .order_by(models.GeneratedResume.created_at.desc())
        .all()
    )


@app.put("/resumes/generated/{resume_id}", response_model=GeneratedResumeOut)
def update_generated_resume(
    resume_id: int,
    update: ResumeTextUpdate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.GeneratedResume)
        .filter(models.GeneratedResume.id == resume_id, models.GeneratedResume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Generated resume not found")

    resume.resume_text = update.resume_text
    db.commit()
    db.refresh(resume)
    return resume


@app.put("/tailored-resumes/{tailored_id}", response_model=TailoredResumeOut)
def update_tailored_resume(
    tailored_id: int,
    update: ResumeTextUpdate,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.TailoredResume)
        .filter(models.TailoredResume.id == tailored_id, models.TailoredResume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Tailored resume not found")

    resume.tailored_text = update.resume_text
    db.commit()
    db.refresh(resume)
    return TailoredResumeOut(
        id=resume.id,
        tailored_text=resume.tailored_text,
        changes_summary=resume.changes_summary,
        created_at=resume.created_at,
    )


def _export_resume_text(resume_text: str, export_format: str, filename_base: str, template: str = "modern") -> StreamingResponse:
    export_format = export_format.lower()
    if export_format == "pdf":
        buffer = build_pdf(resume_text, template=template)
        media_type = "application/pdf"
        filename = f"{filename_base}.pdf"
    elif export_format == "docx":
        buffer = build_docx(resume_text, template=template)
        media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        filename = f"{filename_base}.docx"
    else:
        raise HTTPException(status_code=400, detail="format must be 'pdf' or 'docx'")

    return StreamingResponse(
        buffer,
        media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@app.get("/resumes/templates")
def get_resume_templates():
    from resume_export import TEMPLATES
    return {key: {"label": t["label"], "description": t["description"]} for key, t in TEMPLATES.items()}


@app.get("/resumes/generated/{resume_id}/export")
def export_generated_resume(
    resume_id: int,
    format: str = "pdf",
    template: str = "modern",
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.GeneratedResume)
        .filter(models.GeneratedResume.id == resume_id, models.GeneratedResume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Generated resume not found")

    return _export_resume_text(resume.resume_text, format, f"resume_{resume.id}", template)


@app.get("/tailored-resumes/{tailored_id}/export")
def export_tailored_resume(
    tailored_id: int,
    format: str = "pdf",
    template: str = "modern",
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    resume = (
        db.query(models.TailoredResume)
        .filter(models.TailoredResume.id == tailored_id, models.TailoredResume.user_id == current_user.id)
        .first()
    )
    if not resume:
        raise HTTPException(status_code=404, detail="Tailored resume not found")

    return _export_resume_text(resume.tailored_text, format, f"tailored_resume_{resume.id}", template)


@app.get("/dashboard", response_model=DashboardOut)
def get_dashboard(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # --- Profile completeness ---
    skills_count = len(current_user.skills or [])
    projects_count = len(current_user.projects or [])
    certifications_count = len(current_user.certifications or [])
    internships_count = len(current_user.internships or [])
    profile_complete = skills_count > 0 and projects_count > 0

    # --- Resume / ATS trend ---
    resumes_uploaded = db.query(models.Resume).filter(models.Resume.user_id == current_user.id).count()

    ats_records = (
        db.query(models.ResumeAnalysisRecord)
        .filter(models.ResumeAnalysisRecord.user_id == current_user.id)
        .order_by(models.ResumeAnalysisRecord.created_at.asc())
        .all()
    )
    ats_score_trend = [ScoreTrendPoint(date=r.created_at, score=r.ats_score) for r in ats_records]
    latest_ats_score = ats_score_trend[-1].score if ats_score_trend else None

    generated_resumes_count = (
        db.query(models.GeneratedResume).filter(models.GeneratedResume.user_id == current_user.id).count()
    )
    tailored_resumes_count = (
        db.query(models.TailoredResume).filter(models.TailoredResume.user_id == current_user.id).count()
    )

    # --- Interviews ---
    all_sessions = (
        db.query(models.InterviewSession)
        .filter(models.InterviewSession.user_id == current_user.id)
        .all()
    )
    interviews_completed = sum(1 for s in all_sessions if s.status == "completed")
    interviews_in_progress = sum(1 for s in all_sessions if s.status == "in_progress")

    session_ids = [s.id for s in all_sessions]
    interview_evals = (
        db.query(models.InterviewEvaluation)
        .filter(models.InterviewEvaluation.session_id.in_(session_ids))
        .order_by(models.InterviewEvaluation.created_at.asc())
        .all()
        if session_ids
        else []
    )
    interview_score_trend = [
        ScoreTrendPoint(date=e.created_at, score=e.overall_score) for e in interview_evals
    ]
    latest_interview_score = interview_score_trend[-1].score if interview_score_trend else None

    # --- Eligibility ---
    companies = db.query(models.Company).all()
    companies_checked = len(companies)
    companies_eligible = sum(1 for c in companies if check_eligibility(current_user, c).eligible)

    return DashboardOut(
        skills_count=skills_count,
        projects_count=projects_count,
        certifications_count=certifications_count,
        internships_count=internships_count,
        profile_complete=profile_complete,
        resumes_uploaded=resumes_uploaded,
        latest_ats_score=latest_ats_score,
        ats_score_trend=ats_score_trend,
        generated_resumes_count=generated_resumes_count,
        tailored_resumes_count=tailored_resumes_count,
        interviews_completed=interviews_completed,
        interviews_in_progress=interviews_in_progress,
        latest_interview_score=latest_interview_score,
        interview_score_trend=interview_score_trend,
        companies_checked=companies_checked,
        companies_eligible=companies_eligible,
    )


@app.post("/roadmap/generate", response_model=RoadmapOut)
def generate_my_roadmap(
    request: RoadmapGenerateRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = None
    missing_skills = []
    if request.job_id is not None:
        job = db.query(models.JobPosting).filter(models.JobPosting.id == request.job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job posting not found")
        try:
            match_result = match_skills_semantically(current_user.skills or [], job.required_skills or [])
            missing_skills = match_result.get("missing_skills", [])
        except ValueError:
            student_skills_lower = {s.lower().strip() for s in (current_user.skills or [])}
            missing_skills = [
                s for s in (job.required_skills or []) if s.lower().strip() not in student_skills_lower
            ]

    profile = {
        "skills": current_user.skills or [],
        "projects": current_user.projects or [],
        "career_interest": current_user.career_interest,
        "branch": current_user.branch,
    }

    try:
        result = generate_roadmap(profile, build_job_context(job), missing_skills)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI roadmap generation failed: {str(e)}")

    new_roadmap = models.Roadmap(
        user_id=current_user.id,
        job_posting_id=job.id if job else None,
        title=result["title"],
        weeks=result["weeks"],
    )
    db.add(new_roadmap)
    db.commit()
    db.refresh(new_roadmap)
    return new_roadmap


@app.get("/roadmap", response_model=RoadmapOut)
def get_my_latest_roadmap(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    roadmap = (
        db.query(models.Roadmap)
        .filter(models.Roadmap.user_id == current_user.id)
        .order_by(models.Roadmap.created_at.desc())
        .first()
    )
    if not roadmap:
        raise HTTPException(status_code=404, detail="No roadmap generated yet. Call POST /roadmap/generate first.")
    return roadmap


@app.post("/daily-plan/today", response_model=DailyPlanOut)
def get_or_generate_today_plan(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    today = datetime.utcnow().date()

    # If today's plan already exists, just return it instead of generating a new one
    existing = (
        db.query(models.DailyStudyPlan)
        .filter(
            models.DailyStudyPlan.user_id == current_user.id,
            func.date(models.DailyStudyPlan.date) == str(today),
        )
        .first()
    )
    if existing:
        return existing

    # --- Gather recent performance signals ---
    latest_ats = (
        db.query(models.ResumeAnalysisRecord)
        .filter(models.ResumeAnalysisRecord.user_id == current_user.id)
        .order_by(models.ResumeAnalysisRecord.created_at.desc())
        .first()
    )
    user_sessions = db.query(models.InterviewSession).filter(models.InterviewSession.user_id == current_user.id).all()
    session_ids = [s.id for s in user_sessions]
    latest_interview_eval = (
        db.query(models.InterviewEvaluation)
        .filter(models.InterviewEvaluation.session_id.in_(session_ids))
        .order_by(models.InterviewEvaluation.created_at.desc())
        .first()
        if session_ids
        else None
    )

    performance_parts = []
    if latest_ats:
        performance_parts.append(f"Latest resume ATS score: {latest_ats.ats_score}/100")
    if latest_interview_eval:
        performance_parts.append(
            f"Latest mock interview - overall: {latest_interview_eval.overall_score}, "
            f"technical: {latest_interview_eval.technical_score}, "
            f"needs preparation in: {', '.join(latest_interview_eval.needs_preparation or []) or 'none noted'}"
        )
    performance_summary = "\n".join(performance_parts) if performance_parts else None

    # --- Yesterday's plan and completion ---
    yesterday = today - timedelta(days=1)
    yesterday_plan = (
        db.query(models.DailyStudyPlan)
        .filter(
            models.DailyStudyPlan.user_id == current_user.id,
            func.date(models.DailyStudyPlan.date) == str(yesterday),
        )
        .first()
    )
    yesterday_summary = None
    if yesterday_plan:
        tasks = yesterday_plan.tasks or []
        done_count = sum(1 for t in tasks if t.get("done"))
        yesterday_summary = (
            f"Completed {done_count}/{len(tasks)} tasks: "
            + "; ".join(f"{t['title']} ({'done' if t.get('done') else 'not done'})" for t in tasks)
        )

    # --- Latest roadmap, for context ---
    latest_roadmap = (
        db.query(models.Roadmap)
        .filter(models.Roadmap.user_id == current_user.id)
        .order_by(models.Roadmap.created_at.desc())
        .first()
    )
    roadmap_context = None
    if latest_roadmap:
        roadmap_context = f"Roadmap: {latest_roadmap.title}. Weeks: " + "; ".join(
            f"Week {w['week_number']} - {w['focus_area']}" for w in (latest_roadmap.weeks or [])
        )

    profile = {
        "skills": current_user.skills or [],
        "projects": current_user.projects or [],
        "career_interest": current_user.career_interest,
    }

    try:
        result = generate_daily_plan(profile, roadmap_context, performance_summary, yesterday_summary)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI daily plan generation failed: {str(e)}")

    tasks_with_done_flag = [{**t, "done": False} for t in result.get("tasks", [])]

    new_plan = models.DailyStudyPlan(
        user_id=current_user.id,
        tasks=tasks_with_done_flag,
        performance_note=result.get("performance_note"),
    )
    db.add(new_plan)
    db.commit()
    db.refresh(new_plan)
    return new_plan


@app.put("/daily-plan/{plan_id}/complete", response_model=DailyPlanOut)
def mark_tasks_complete(
    plan_id: int,
    request: CompleteTasksRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    plan = (
        db.query(models.DailyStudyPlan)
        .filter(models.DailyStudyPlan.id == plan_id, models.DailyStudyPlan.user_id == current_user.id)
        .first()
    )
    if not plan:
        raise HTTPException(status_code=404, detail="Daily plan not found")

    tasks = plan.tasks or []
    for idx in request.completed_task_indices:
        if 0 <= idx < len(tasks):
            tasks[idx]["done"] = True
    plan.tasks = tasks  # reassign so SQLAlchemy detects the JSON column changed

    db.commit()
    db.refresh(plan)
    return plan


@app.get("/daily-plan/history", response_model=List[DailyPlanOut])
def get_daily_plan_history(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return (
        db.query(models.DailyStudyPlan)
        .filter(models.DailyStudyPlan.user_id == current_user.id)
        .order_by(models.DailyStudyPlan.date.desc())
        .all()
    )


# Fixed set of real placement-exam aptitude categories (TCS NQT, Infosys, Amazon-style tests),
# grouped so the frontend can show them under clear headings rather than one long flat list.
APTITUDE_TOPICS = {
    "Quantitative Aptitude": [
        "Percentages", "Profit and Loss", "Time and Work", "Time, Speed and Distance",
        "Ratio and Proportion", "Averages", "Simple and Compound Interest", "Number Series",
        "Permutations and Combinations", "Probability", "Mensuration", "Clocks and Calendars",
        "Data Interpretation",
    ],
    "Logical Reasoning": [
        "Logical Reasoning", "Blood Relations", "Coding-Decoding", "Syllogisms",
        "Seating Arrangement", "Direction Sense", "Puzzles", "Statement and Assumption",
        "Cubes and Dice", "Figure Series",
    ],
    "Verbal Ability": [
        "Reading Comprehension", "Sentence Correction", "Synonyms and Antonyms", "Para Jumbles",
        "Fill in the Blanks", "Sentence Completion", "Idioms and Phrases",
    ],
}


@app.get("/aptitude/topics")
def get_aptitude_topics():
    return APTITUDE_TOPICS


@app.post("/aptitude/questions/generate", response_model=AptitudeQuestionOut)
def generate_aptitude_q(
    request: AptitudeQuestionRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        result = generate_aptitude_question(request.topic, request.difficulty)
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"AI question generation failed: {str(e)}")

    options = result.get("options", [])
    if len(options) != 4:
        raise HTTPException(status_code=502, detail="AI did not return exactly 4 options, please try again")

    new_question = models.AptitudeQuestion(
        topic=request.topic,
        difficulty=request.difficulty,
        question_text=result["question_text"],
        options=options,
        correct_answer=result["correct_answer"],
        explanation=result["explanation"],
    )
    db.add(new_question)
    db.commit()
    db.refresh(new_question)
    return new_question


@app.get("/aptitude/questions", response_model=List[AptitudeQuestionOut])
def list_aptitude_questions(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return db.query(models.AptitudeQuestion).order_by(models.AptitudeQuestion.created_at.desc()).all()


@app.post("/aptitude/questions/{question_id}/answer", response_model=AptitudeAnswerResult)
def answer_aptitude_question(
    question_id: int,
    answer: AptitudeAnswerRequest,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    question = db.query(models.AptitudeQuestion).filter(models.AptitudeQuestion.id == question_id).first()
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")

    is_correct = answer.selected_answer.strip() == question.correct_answer.strip()

    attempt = models.AptitudeAttempt(
        user_id=current_user.id,
        question_id=question.id,
        selected_answer=answer.selected_answer,
        is_correct=1 if is_correct else 0,
    )
    db.add(attempt)
    db.commit()

    return AptitudeAnswerResult(
        is_correct=is_correct,
        correct_answer=question.correct_answer,
        explanation=question.explanation,
    )


@app.get("/aptitude/attempts", response_model=List[AptitudeAttemptOut])
def get_my_aptitude_attempts(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    attempts = (
        db.query(models.AptitudeAttempt)
        .filter(models.AptitudeAttempt.user_id == current_user.id)
        .order_by(models.AptitudeAttempt.created_at.desc())
        .all()
    )

    results = []
    for attempt in attempts:
        question = db.query(models.AptitudeQuestion).filter(models.AptitudeQuestion.id == attempt.question_id).first()
        if not question:
            continue  # skip if the question was somehow deleted
        results.append(
            AptitudeAttemptOut(
                id=attempt.id,
                question_text=question.question_text,
                topic=question.topic,
                difficulty=question.difficulty,
                options=question.options,
                selected_answer=attempt.selected_answer,
                correct_answer=question.correct_answer,
                is_correct=bool(attempt.is_correct),
                explanation=question.explanation,
                created_at=attempt.created_at,
            )
        )
    return results


@app.get("/eligibility", response_model=List[EligibilityResult])
def get_my_eligibility(
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    companies = db.query(models.Company).all()
    return [check_eligibility(current_user, company) for company in companies]


@app.get("/eligibility/{company_id}", response_model=EligibilityResult)
def get_my_eligibility_for_company(
    company_id: int,
    current_user: models.User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    company = db.query(models.Company).filter(models.Company.id == company_id).first()
    if not company:
        raise HTTPException(status_code=404, detail="Company not found")
    return check_eligibility(current_user, company)