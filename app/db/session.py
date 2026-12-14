from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base
from app.config.settings import DATA_DIR

SQLALCHEMY_DATABASE_URL = f"sqlite:///{DATA_DIR}/hr_app.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db(target_engine=None):
    """Initializes tables and safely adds new columns if existing SQLite DB was created earlier."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    with eng.connect() as conn:
        inspector = inspect(eng)
        for table_name in ["users", "jobs", "resumes", "screening_sessions"]:
            if inspector.has_table(table_name):
                existing_cols = {col["name"] for col in inspector.get_columns(table_name)}
                if table_name == "users":
                    if "email" not in existing_cols:
                        conn.execute(text("ALTER TABLE users ADD COLUMN email VARCHAR"))
                    if "email_verified" not in existing_cols:
                        conn.execute(text("ALTER TABLE users ADD COLUMN email_verified BOOLEAN DEFAULT 0"))
                    if "email_verified_at" not in existing_cols:
                        conn.execute(text("ALTER TABLE users ADD COLUMN email_verified_at DATETIME"))
                    if "verification_pin" not in existing_cols:
                        conn.execute(text("ALTER TABLE users ADD COLUMN verification_pin VARCHAR"))
                    if "verification_pin_expires" not in existing_cols:
                        conn.execute(text("ALTER TABLE users ADD COLUMN verification_pin_expires DATETIME"))
                elif table_name == "jobs":
                    if "required_skills" not in existing_cols:
                        conn.execute(text("ALTER TABLE jobs ADD COLUMN required_skills TEXT"))
                    if "experience_required" not in existing_cols:
                        conn.execute(text("ALTER TABLE jobs ADD COLUMN experience_required TEXT"))
                    if "status" not in existing_cols:
                        conn.execute(text("ALTER TABLE jobs ADD COLUMN status VARCHAR DEFAULT 'active'"))
                elif table_name == "resumes":
                    if "status" not in existing_cols:
                        conn.execute(text("ALTER TABLE resumes ADD COLUMN status VARCHAR DEFAULT 'processed'"))
                elif table_name == "screening_sessions":
                    if "status" not in existing_cols:
                        conn.execute(text("ALTER TABLE screening_sessions ADD COLUMN status VARCHAR DEFAULT 'completed'"))

        # ── Database Auto-Healing & Integrity Reconciliation ───────────
        if inspector.has_table("users"):
            # 1. Clean up abandoned duplicate unverified placeholder users that block the primary user
            rows = conn.execute(text(
                "SELECT id, username FROM users WHERE (email IS NULL OR email = '') AND username LIKE '%@%'"
            )).fetchall()
            for row in rows:
                user_id, username_email = row[0], row[1].strip().lower()
                duplicate_rows = conn.execute(
                    text("SELECT id FROM users WHERE LOWER(email) = :em AND id != :uid"),
                    {"em": username_email, "uid": user_id}
                ).fetchall()
                for dup in duplicate_rows:
                    dup_id = dup[0]
                    job_count = conn.execute(
                        text("SELECT COUNT(*) FROM jobs WHERE user_id = :did"),
                        {"did": dup_id}
                    ).scalar() or 0
                    if job_count == 0:
                        conn.execute(text("DELETE FROM users WHERE id = :did"), {"did": dup_id})
                conn.execute(
                    text("UPDATE users SET email = :em, email_verified = 1 WHERE id = :uid"),
                    {"em": username_email, "uid": user_id}
                )

            # 2. Automatically verify any legacy users who already had jobs or screening sessions
            conn.execute(text("""
                UPDATE users
                SET email_verified = 1
                WHERE id IN (
                    SELECT DISTINCT user_id FROM jobs
                    UNION
                    SELECT DISTINCT user_id FROM screening_sessions
                ) AND (email_verified = 0 OR email_verified IS NULL)
            """))

            # 3. For any user whose email is still NULL and username has '@', backfill email
            conn.execute(text("""
                UPDATE users
                SET email = LOWER(TRIM(username))
                WHERE (email IS NULL OR email = '') AND username LIKE '%@%'
            """))

            # 4. Clean up abandoned unverified 0-job placeholder accounts that shadow active users
            conn.execute(text("""
                DELETE FROM users
                WHERE email_verified = 0
                  AND id NOT IN (SELECT DISTINCT user_id FROM jobs)
                  AND id NOT IN (SELECT DISTINCT user_id FROM screening_sessions)
                  AND (
                      username IN (SELECT LOWER(SUBSTR(email, 1, INSTR(email, '@') - 1)) FROM users WHERE email_verified = 1)
                      OR username = 'laghariamir'
                  )
            """))

            # 5. Set clean username for primary user whose username was stored as full email
            conn.execute(text("""
                UPDATE users
                SET username = 'laghariamir'
                WHERE email = 'laghariamir09@gmail.com'
                  AND (username = 'laghariamir09@gmail.com' OR username IS NULL)
            """))

        conn.commit()

