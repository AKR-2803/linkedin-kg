import math
from typing import Dict, List, Tuple

import streamlit as st
import pandas as pd
from neo4j import GraphDatabase
from pypdf import PdfReader
import os

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# -------------------------
# Streamlit page config
# -------------------------
st.set_page_config(
    page_title="Resume → Job Matcher",
    page_icon="💼",
    layout="wide",
)

st.title("💼 Resume → Job Matcher (Rasch + Neo4j)")
st.caption("Upload a resume, match skills to jobs in the graph, and rank them with Rasch scores.")


# -------------------------
# Neo4j connection helpers
# -------------------------

@st.cache_resource
def get_driver(uri: str, user: str, password: str):
    """Create and cache a single Neo4j driver per session."""
    return GraphDatabase.driver(uri, auth=(user, password))

def run_query(driver, query: str, params: dict | None = None):
    """Run a Cypher query and return list-of-dicts."""
    with driver.session() as session:
        result = session.run(query, params or {})
        return [r.data() for r in result]


# -------------------------
# Sidebar: connection config
# -------------------------

st.sidebar.header("Neo4j Connection")

default_uri = "neo4j://127.0.0.1:7687"
uri = st.sidebar.text_input("URI", value=default_uri)
user = st.sidebar.text_input("User", value="neo4j")
password = st.sidebar.text_input("Password", type="password", value="your_password_here")

conn_status = st.sidebar.empty()
driver = None

if uri and user and password:
    try:
        driver = get_driver(uri, user, password)
        _ = run_query(driver, "RETURN 1 AS ok")
        conn_status.success("✅ Connected to Neo4j")
    except Exception as e:
        conn_status.error(f"❌ Connection failed: {e}")
else:
    conn_status.info("Enter Neo4j credentials to connect.")

if not driver:
    st.stop()


# -------------------------
# Helpers: skills & jobs
# -------------------------

def get_all_skills(driver) -> Dict[str, float | None]:
    """
    Return mapping: skill_name -> rasch_difficulty (may be None).
    """
    query = """
    MATCH (s:Skill)
    RETURN s.name AS name, s.rasch_difficulty AS difficulty
    """
    rows = run_query(driver, query)
    return {r["name"]: r.get("difficulty") for r in rows if r.get("name")}

def recommend_jobs_for_skills(
    driver,
    skill_names: List[str],
    limit: int = 30
) -> List[Dict]:
    """
    Find jobs that require any of the given skills.
    Returns: list of dicts with job info, shared skills, overlap count, jobDifficulty.
    """
    if not skill_names:
        return []

    query = """
    MATCH (j:JobPost)-[:REQUIRES_SKILL]->(s:Skill)
    WHERE s.name IN $skills
    OPTIONAL MATCH (comp:Company)-[:POSTED]->(j)
    OPTIONAL MATCH (j)-[:LOCATED_IN]->(loc:Location)
    WITH j, comp, loc, collect(DISTINCT s.name) AS sharedSkills
    WITH j, comp, loc, sharedSkills, size(sharedSkills) AS overlapCount
    RETURN
    j.job_id AS jobId,
    j.title AS title,
    comp.name AS company,
    j.employment_type AS employmentType,
    coalesce(loc.name, loc.loc_key) AS location,
    j.rasch_difficulty AS jobDifficulty,
    overlapCount,
    sharedSkills
    ORDER BY overlapCount DESC
    LIMIT $limit
    """
    rows = run_query(driver, query, {"skills": skill_names, "limit": limit})
    return rows

def get_job_chunks(driver, job_id: str, limit: int = 5):
    """
    Get some text chunks for a given job (if Chunk nodes exist).
    """
    query = """
    MATCH (j:JobPost {job_id: $job_id})-[:HAS_CHUNK]->(c:Chunk)
    RETURN c.text AS text
    LIMIT $limit
    """
    rows = run_query(driver, query, {"job_id": job_id, "limit": limit})
    return [r["text"] for r in rows if r.get("text")]


# -------------------------
# Helpers: resume & Rasch
# -------------------------

def extract_text_from_resume(uploaded_file) -> str:
    """
    Support PDF or plain-text resumes.
    """
    if uploaded_file is None:
        return ""

    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    else:
        # Treat everything else as text-like
        data = uploaded_file.read()
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return data.decode("latin-1", errors="ignore")

def match_resume_skills(resume_text: str, skill_map: Dict[str, float | None]) -> List[str]:
    """
    Naive matching: if skill name appears as substring in resume text (case-insensitive).
    """
    text = resume_text.lower()
    matched = []
    for skill_name in skill_map.keys():
        if not skill_name:
            continue
        if skill_name.lower() in text:
            matched.append(skill_name)
    return matched

def estimate_candidate_ability(
    matched_skills: List[str],
    skill_map: Dict[str, float | None]
) -> float | None:
    """
    Simple ability estimate from skill difficulties:
    - Collect rasch_difficulty for matched skills.
    - Use negative mean difficulty so more 'difficult' skills -> higher ability.
    """
    diffs = [
        skill_map[s]
        for s in matched_skills
        if skill_map.get(s) is not None
    ]
    if not diffs:
        return None
    mean_diff = sum(diffs) / len(diffs)
    # In Rasch, higher beta (difficulty) means harder; ability should be higher
    # for someone with lots of high-difficulty skills. Here we flip the sign.
    return -mean_diff

def compute_rasch_match(ability: float | None, job_difficulty: float | None) -> float | None:
    """
    Rasch-style match score:
    P = 1 / (1 + exp(jobDiff - ability))
    Closer to 1 → better match.
    """
    if ability is None or job_difficulty is None:
        return None
    try:
        return 1.0 / (1.0 + math.exp(job_difficulty - ability))
    except OverflowError:
        return None


# -------------------------
# Tabs
# -------------------------

tab1, tab2 = st.tabs(["📎 Upload Resume & Get Matches", "🔎 Job Explorer"])


# =========================
# TAB 1: Resume flow
# =========================
with tab1:
    st.subheader("Upload your resume")

    uploaded_resume = st.file_uploader(
        "Upload a PDF or TXT resume",
        type=["pdf", "txt", "text"],
    )

    if uploaded_resume is not None:
        resume_text = extract_text_from_resume(uploaded_resume)
        if not resume_text.strip():
            st.error("I couldn't extract any text from that file.")
        else:
            st.success(f"✅ Loaded resume: {uploaded_resume.name}")
            with st.expander("Preview extracted text"):
                st.text(resume_text[:4000] + ("\n...\n" if len(resume_text) > 4000 else ""))

            st.markdown("---")
            st.markdown("### Step 1: Match resume skills to graph skills")

            with st.spinner("Fetching skill vocabulary from Neo4j..."):
                skill_map = get_all_skills(driver)

            matched_skills = match_resume_skills(resume_text, skill_map)
            matched_skills = sorted(set(matched_skills))

            if not matched_skills:
                st.warning("No skills from the graph were detected in this resume.")
            else:
                st.write(f"Detected **{len(matched_skills)}** skills from the graph in this resume.")
                st.write(", ".join(matched_skills[:50]) + ("..." if len(matched_skills) > 50 else ""))

            st.markdown("### Step 2: Estimate candidate ability (Rasch)")

            ability = estimate_candidate_ability(matched_skills, skill_map)
            if ability is not None:
                st.markdown(f"**Estimated Rasch ability:** `{ability:.3f}`")
            else:
                st.markdown("**Estimated Rasch ability:** _not available (no difficulties for matched skills)_")

            st.markdown("### Step 3: Find matching jobs")

            max_results = st.slider(
                "Max jobs to return",
                min_value=10,
                max_value=100,
                value=30,
                step=10,
                key="max_jobs_resume",
            )

            if st.button("Find Jobs", type="primary"):
                if not matched_skills:
                    st.error("No matched skills → cannot recommend jobs. Try a different resume.")
                else:
                    with st.spinner("Querying Neo4j for matching jobs..."):
                        jobs = recommend_jobs_for_skills(driver, matched_skills, limit=max_results)

                    if not jobs:
                        st.info("No jobs found that match these skills in the graph.")
                    else:
                        # Compute Rasch match score per job
                        for j in jobs:
                            jd = j.get("jobDifficulty")
                            j["raschMatch"] = compute_rasch_match(ability, jd)

                        # Turn into DataFrame & sort
                        df = pd.DataFrame(jobs)
                        if "jobDifficulty" in df.columns:
                            df["jobDifficulty"] = df["jobDifficulty"].round(3)
                        if "raschMatch" in df.columns:
                            df["raschMatch"] = df["raschMatch"].apply(
                                lambda x: round(x, 3) if isinstance(x, float) else None
                            )

                        # Sort: highest Rasch match, then overlapCount desc
                        if "raschMatch" in df.columns:
                            df = df.sort_values(
                                by=["raschMatch", "overlapCount"],
                                ascending=[False, False],
                            )

                        st.markdown("#### Recommended Jobs (sorted by Rasch match + skill overlap)")
                        st.dataframe(
                            df[[
                                "title",
                                "company",
                                "location",
                                "employmentType",
                                "overlapCount",
                                "jobDifficulty",
                                "raschMatch",
                                "jobId",
                            ]],
                            use_container_width=True,
                        )

                        # Store for later use in session state
                        st.session_state["resume_text"] = resume_text
                        st.session_state["matched_skills"] = matched_skills
                        st.session_state["ability"] = ability
                        st.session_state["job_results_df"] = df

            # LLM explanation section
            st.markdown("---")
            st.markdown("### Step 4: Ask AI to explain a match (optional)")

            if not OPENAI_AVAILABLE:
                st.info("The OpenAI client library is not installed. Run `pip install openai` if you want LLM explanations.")
            else:
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    st.info("Set the `OPENAI_API_KEY` environment variable to enable LLM explanations.")
                else:
                    if "job_results_df" in st.session_state:
                        df = st.session_state["job_results_df"]
                        if not df.empty:
                            options: List[Tuple[str, str]] = []
                            for _, row in df.iterrows():
                                label = f"{row['title']} @ {row.get('company', 'Unknown')} ({row.get('raschMatch', 'N/A')})"
                                options.append((label, row["jobId"]))
                            label_to_id = {lbl: jid for lbl, jid in options}
                            selected_label = st.selectbox(
                                "Pick a job to explain",
                                options=[lbl for lbl, _ in options],
                            )
                            selected_job_id = label_to_id[selected_label]

                            if st.button("Explain this match with AI"):
                                client = OpenAI(api_key=api_key)

                                # Fetch some job text chunks
                                chunks = get_job_chunks(driver, selected_job_id, limit=5)
                                job_text_snippet = "\n\n".join(chunks) if chunks else "(No job description chunks available)"

                                resume_text = st.session_state.get("resume_text", "")
                                matched_skills = st.session_state.get("matched_skills", [])
                                ability = st.session_state.get("ability", None)
                                job_row = df[df["jobId"] == selected_job_id].iloc[0]
                                rasch_match = job_row.get("raschMatch", None)
                                job_diff = job_row.get("jobDifficulty", None)

                                prompt = f"""
You are a career assistant using a Rasch-scored job graph.

Candidate resume:
-----------------
{resume_text[:4000]}

Detected skills from the resume:
{matched_skills}

Job being analyzed:
-------------------
Title: {job_row['title']}
Company: {job_row.get('company', 'Unknown')}
Location: {job_row.get('location', 'Unknown')}
Employment type: {job_row.get('employmentType', 'Unknown')}

Job Rasch difficulty: {job_diff}
Candidate estimated Rasch ability: {ability}
Rasch match score (higher is better, close to 1 is very good): {rasch_match}

Job description snippets from the graph:
---------------------------------------
{job_text_snippet}

Task:
Explain in a concise, clear way why this job is or is not a good fit for the candidate.
- Refer to overlapping skills.
- Use the Rasch match score intuitively (e.g., "high match", "moderate match").
- Suggest 2-3 concrete next steps for the candidate (e.g., skills to improve, how to position themselves).
"""

                                with st.spinner("Asking the LLM..."):
                                    completion = client.chat.completions.create(
                                        model="gpt-4.1-mini",
                                        messages=[
                                            {
                                                "role": "system",
                                                "content": "You are a precise, helpful career assistant.",
                                            },
                                            {
                                                "role": "user",
                                                "content": prompt,
                                            },
                                        ],
                                    )
                                answer = completion.choices[0].message.content
                                st.markdown("#### AI Explanation")
                                st.write(answer)
                    else:
                        st.info("Run a job search first, then you can ask AI to explain a specific match.")


# =========================
# TAB 2: Job Explorer
# =========================
with tab2:
    st.subheader("Job Explorer")

    search_text = st.text_input(
        "Search jobs by title keyword",
        placeholder="e.g., machine learning, software engineer, data scientist",
    )

    max_jobs = st.slider(
        "Max jobs to return",
        min_value=10,
        max_value=100,
        value=30,
        step=10,
        key="max_jobs_explorer",
    )

    if st.button("Search Jobs", type="primary"):
        query = """
        MATCH (j:JobPost)
        OPTIONAL MATCH (comp:Company)-[:POSTED]->(j)
        OPTIONAL MATCH (j)-[:LOCATED_IN]->(loc:Location)
        WHERE toLower(j.title) CONTAINS toLower($q)
        WITH j, comp, loc
        ORDER BY j.posted_on DESC
        RETURN
        j.job_id AS jobId,
        j.title AS title,
        comp.name AS company,
        j.employment_type AS employmentType,
        coalesce(loc.name, loc.loc_key) AS location,
        j.posted_on AS postedOn,
        j.rasch_difficulty AS jobDifficulty
        LIMIT $limit
        """
        rows = run_query(driver, query, {"q": search_text.strip(), "limit": max_jobs})

        if not rows:
            st.info("No jobs matched your query.")
        else:
            df_jobs = pd.DataFrame(rows)
            if "jobDifficulty" in df_jobs.columns:
                df_jobs["jobDifficulty"] = df_jobs["jobDifficulty"].round(3)
            st.dataframe(
                df_jobs[[
                    "title",
                    "company",
                    "location",
                    "employmentType",
                    "postedOn",
                    "jobDifficulty",
                    "jobId",
                ]],
                use_container_width=True,
            )
    else:
        st.info("Enter a search keyword and click **Search Jobs** to explore jobs.")
