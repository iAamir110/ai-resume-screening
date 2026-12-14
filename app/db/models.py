import uuid
import datetime
from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime, Text, JSON, Boolean
from sqlalchemy.orm import relationship
from app.db.session import Base

def generate_uuid():
    return uuid.uuid4().hex

class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True, default=generate_uuid)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True, nullable=True)
    password_hash = Column(String)
    email_verified = Column(Boolean, default=False)
    email_verified_at = Column(DateTime, nullable=True)
    verification_pin = Column(String, nullable=True)
    verification_pin_expires = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    jobs = relationship("Job", back_populates="owner")


class Job(Base):
    __tablename__ = "jobs"
    id = Column(String, primary_key=True, default=generate_uuid)
    user_id = Column(String, ForeignKey("users.id"))
    title = Column(String)
    description = Column(Text)
    required_skills = Column(String, nullable=True)
    experience_required = Column(String, nullable=True)
    status = Column(String, default="active")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    owner = relationship("User", back_populates="jobs")
    sessions = relationship("ScreeningSession", back_populates="job")


class Candidate(Base):
    __tablename__ = "candidates"
    id = Column(String, primary_key=True, default=generate_uuid)
    internal_id = Column(String, unique=True, index=True)
    name = Column(String)
    email = Column(String, nullable=True)
    phone = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    resumes = relationship("Resume", back_populates="candidate")
    results = relationship("ScreeningResult", back_populates="candidate")


class Resume(Base):
    __tablename__ = "resumes"
    id = Column(String, primary_key=True, default=generate_uuid)
    candidate_id = Column(String, ForeignKey("candidates.id"))
    safe_filename = Column(String)
    parsed_text = Column(Text)
    status = Column(String, default="processed")
    upload_timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    candidate = relationship("Candidate", back_populates="resumes")
    results = relationship("ScreeningResult", back_populates="resume")


class ScreeningSession(Base):
    __tablename__ = "screening_sessions"
    id = Column(String, primary_key=True, default=generate_uuid)
    job_id = Column(String, ForeignKey("jobs.id"))
    user_id = Column(String, ForeignKey("users.id"))
    model_version = Column(String)
    status = Column(String, default="completed")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    job = relationship("Job", back_populates="sessions")
    results = relationship("ScreeningResult", back_populates="session", cascade="all, delete-orphan")


class ScreeningResult(Base):
    __tablename__ = "screening_results"
    id = Column(String, primary_key=True, default=generate_uuid)
    session_id = Column(String, ForeignKey("screening_sessions.id"))
    candidate_id = Column(String, ForeignKey("candidates.id"))
    resume_id = Column(String, ForeignKey("resumes.id"))
    score = Column(Float)
    rank = Column(Integer)
    explanation = Column(JSON)
    semantic_sim = Column(Float, nullable=True)
    keyword_ratio = Column(Float, nullable=True)
    length_ratio = Column(Float, nullable=True)
    ml_hire_probability = Column(Float, nullable=True)
    model_version = Column(String)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("ScreeningSession", back_populates="results")
    candidate = relationship("Candidate", back_populates="results")
    resume = relationship("Resume", back_populates="results")
