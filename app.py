import math
import json
from typing import Dict, List, Tuple

import streamlit as st
import pandas as pd
from neo4j import GraphDatabase
from pypdf import PdfReader
import os
from dotenv import load_dotenv

load_dotenv()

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
st.caption("Upload a resume, describe what you're looking for, and match to jobs using Rasch + a knowledge graph.")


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

default_uri = os.getenv("NEO4J_URI", "neo4j+s://87416259.databases.neo4j.io")
uri = st.sidebar.text_input("URI", value=default_uri)
user = st.sidebar.text_input("User", value=os.getenv("NEO4J_USER", "neo4j"))
password = st.sidebar.text_input(
    "Password",
    type="password",
    value=os.getenv("NEO4J_PASSWORD", "your_password_here"),
)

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
# Helpers: skills, jobs, chunks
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

def recommend_jobs_for_skills_with_filters(
    driver,
    skill_names: List[str],
    title_keywords: List[str],
    location_keywords: List[str],
    limit: int = 30,
) -> List[Dict]:
    """
    Find jobs that require any of the given skills, and optionally filter
    by title and location keywords.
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
    WHERE
      (size($title_keywords) = 0 OR any(k IN $title_keywords WHERE toLower(j.title) CONTAINS toLower(k))) AND
      (size($location_keywords) = 0 OR any(k IN $location_keywords WHERE toLower(coalesce(loc.name, loc.loc_key, '')) CONTAINS toLower(k)))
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
    rows = run_query(
        driver,
        query,
        {
            "skills": skill_names,
            "title_keywords": title_keywords,
            "location_keywords": location_keywords,
            "limit": limit,
        },
    )
    return rows

def recommend_jobs_for_skills_relaxed(
    driver,
    skill_names: List[str],
    limit: int = 30,
) -> List[Dict]:
    """
    Relaxed recommender: ignore title/location filters and just
    find jobs that match the candidate's skills.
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
    rows = run_query(
        driver,
        query,
        {
            "skills": skill_names,
            "limit": limit,
        },
    )
    return rows

def get_job_chunks(driver, job_id: str, limit: int = 5) -> List[str]:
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
    return -mean_diff  # harder skills -> higher ability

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
# LLM helpers
# -------------------------

def get_openai_client() -> OpenAI | None:
    if not OPENAI_AVAILABLE:
        return None
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)

def parse_search_query_with_llm(client: OpenAI, user_query: str) -> dict:
    """
    Use the LLM to turn a natural-language job request into structured filters.
    Returns a dict with keys:
      - title_keywords: List[str]
      - location_keywords: List[str]
      - field_keywords: List[str]
      - seniority: str
    """
    system_msg = (
        "You help a job recommender interpret a user's job search request. "
        "Extract 1-3 concise phrases for job titles, 1-3 for locations, "
        "1-3 for fields/domains (like AI, data science), and a single "
        "seniority level from: entry-level, junior, mid, senior, any. "
        "Respond ONLY with valid JSON with keys: "
        "title_keywords, location_keywords, field_keywords, seniority."
    )
    user_msg = f"User job search request:\n\n{user_query}"

    completion = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
    )
    raw = completion.choices[0].message.content
    try:
        parsed = json.loads(raw)
        # Ensure basic structure
        parsed.setdefault("title_keywords", [])
        parsed.setdefault("location_keywords", [])
        parsed.setdefault("field_keywords", [])
        parsed.setdefault("seniority", "any")
        # Coerce lists
        for k in ["title_keywords", "location_keywords", "field_keywords"]:
            if not isinstance(parsed[k], list):
                parsed[k] = [str(parsed[k])]
        parsed["seniority"] = str(parsed["seniority"])
        return parsed
    except Exception:
        # Fallback: no filters
        return {
            "title_keywords": [],
            "location_keywords": [],
            "field_keywords": [],
            "seniority": "any",
        }


# -------------------------
# Tabs
# -------------------------

tab1, tab2 = st.tabs(["📎 Resume + Natural Language Search", "🔎 Job Explorer"])


# =========================
# TAB 1: Resume + NL search
# =========================
with tab1:
    st.subheader("1. Upload your resume")

    uploaded_resume = st.file_uploader(
        "Upload a PDF or TXT resume",
        type=["pdf", "txt", "text"],
    )

    resume_text = ""
    matched_skills: List[str] = []
    ability: float | None = None

    if uploaded_resume is not None:
        resume_text = extract_text_from_resume(uploaded_resume)
        if not resume_text.strip():
            st.error("I couldn't extract any text from that file.")
        else:
            st.success(f"✅ Loaded resume: {uploaded_resume.name}")

            with st.expander("Preview extracted text"):
                st.text(resume_text[:4000] + ("\n...\n" if len(resume_text) > 4000 else ""))

            st.markdown("---")
            st.markdown("### 2. Skills + Rasch ability from the graph")

            with st.spinner("Fetching skill vocabulary from Neo4j..."):
                skill_map = get_all_skills(driver)

            matched_skills = sorted(set(match_resume_skills(resume_text, skill_map)))

            if not matched_skills:
                st.warning("No skills from the graph were detected in this resume.")
            else:
                st.write(f"Detected **{len(matched_skills)}** skills from the graph in this resume.")
                st.write(", ".join(matched_skills[:50]) + ("..." if len(matched_skills) > 50 else ""))

            ability = estimate_candidate_ability(matched_skills, skill_map)
            if ability is not None:
                st.markdown(f"**Estimated Rasch ability:** `{ability:.3f}`")
            else:
                st.markdown("**Estimated Rasch ability:** _not available (no difficulties for matched skills)_")

            # Save to session for multi-turn use
            st.session_state["resume_text"] = resume_text
            st.session_state["matched_skills"] = matched_skills
            st.session_state["ability"] = ability

    else:
        st.info("Upload a resume above to get started.")

    st.markdown("---")
    st.subheader("3. Describe what you're looking for")

    user_query = st.chat_input("Describe the kind of job you want (role, level, location, domain)...")

    if user_query:
        if "resume_text" not in st.session_state or not st.session_state["resume_text"].strip():
            st.error("Please upload a resume first so I can match your skills.")
        else:
            resume_text = st.session_state["resume_text"]
            matched_skills = st.session_state.get("matched_skills", [])
            ability = st.session_state.get("ability", None)

            if not matched_skills:
                st.warning("I couldn't detect any skills from your resume in the graph, so Rasch-based matching may not work well.")
            else:
                st.markdown(f"**Your request:** {user_query}")

                client = get_openai_client()
                parsed_filters = {
                    "title_keywords": [],
                    "location_keywords": [],
                    "field_keywords": [],
                    "seniority": "any",
                }

                if client is None:
                    st.info("OpenAI API key not found or client not available. I'll ignore the text filters and match only by skills.")
                else:
                    with st.spinner("Let me interpret your request with the LLM..."):
                        parsed_filters = parse_search_query_with_llm(client, user_query)

                    with st.expander("Parsed filters (debug)"):
                        st.json(parsed_filters)

                title_keywords = parsed_filters.get("title_keywords", [])
                location_keywords = parsed_filters.get("location_keywords", [])

                with st.spinner("Querying the graph for matching jobs..."):
                    jobs = recommend_jobs_for_skills_with_filters(
                        driver,
                        matched_skills,
                        title_keywords=title_keywords,
                        location_keywords=location_keywords,
                        limit=50,
                    )

                fallback_used = False

                if not jobs:
                    st.warning("No jobs matched your skills **and** the filters in your request. I'll relax the filters and look for the closest matches based on your skills only.")
                    with st.spinner("Looking for closest matches based on your skills..."):
                        fallback_jobs = recommend_jobs_for_skills_relaxed(
                            driver,
                            matched_skills,
                            limit=50,
                        )
                    if not fallback_jobs:
                        st.info("I couldn't find any jobs in the graph that use your detected skills. Try a different resume or broaden your experience.")
                        st.stop()
                    else:
                        jobs = fallback_jobs
                        fallback_used = True

                # At this point, `jobs` is non-empty: either exact or relaxed
                # Compute Rasch match score per job
                for j in jobs:
                    jd = j.get("jobDifficulty")
                    j["raschMatch"] = compute_rasch_match(ability, jd)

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

                if fallback_used:
                    st.markdown("### 4. Closest matches (filters relaxed)")
                    st.caption("No exact matches for your requested role/location; these are the best matches based on your skills and Rasch scores.")
                else:
                    st.markdown("### 4. Recommended jobs")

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

                # Store results
                st.session_state["job_results_df"] = df
                st.session_state["last_user_query"] = user_query

                # LLM explanation for the top job (if available)
                st.markdown("---")
                st.markdown("### 5. AI explanation for the top match")

                client = get_openai_client()
                if client is None:
                    st.info("Set OPENAI_API_KEY and install `openai` to get AI explanations.")
                else:
                    top_row = df.iloc[0]
                    job_id = top_row["jobId"]
                    job_chunks = get_job_chunks(driver, job_id, limit=5)
                    job_text_snippet = "\n\n".join(job_chunks) if job_chunks else "(No job description chunks available)"

                    rasch_match = top_row.get("raschMatch", None)
                    job_diff = top_row.get("jobDifficulty", None)

                    prompt = f"""
                You are a 캐areer assistant using a Rasch-scored job graph.

                Candidate resume:
                -----------------
                {resume_text[:4000]}

                Detected skills from the resume:
                {matched_skills}

                User's job search request:
                --------------------------
                {user_query}

                Whether filters were relaxed:
                -----------------------------
                {"Filters were relaxed because no exact matches were found." if fallback_used else "Filters were not relaxed; this is an exact match for the user's request."}

                Job being analyzed (top recommended job):
                -----------------------------------------
                Title: {top_row['title']}
                Company: {top_row.get('company', 'Unknown')}
                Location: {top_row.get('location', 'Unknown')}
                Employment type: {top_row.get('employmentType', 'Unknown')}

                Job Rasch difficulty: {job_diff}
                Candidate estimated Rasch ability: {ability}
                Rasch match score (higher is better, close to 1): {rasch_match}

                Job description snippets from the graph:
                ---------------------------------------
                {job_text_snippet}

                Task:
                Explain in a concise, clear way why this job is or is not a good fit for the candidate, given their resume and request.
                - Refer to overlapping skills and the user's stated preferences (role, level, location, domain).
                - Use the Rasch match score intuitively (e.g., "high match", "moderate match").
                - If filters were relaxed, briefly explain how this job differs from what they asked for but is still relevant.
                - Suggest 2-3 concrete next steps for the candidate (skills to improve, how to position themselves, etc.).
                """

                    with st.spinner("Asking the LLM to explain the top match..."):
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


# =========================
# TAB 2: Job Explorer
# =========================
with tab2:
    st.subheader("Job Explorer")

    search_text = st.text_input(
        "Search jobs by title keyword",
        placeholder="e.g., machine learning, software engineer, data scientist",
        key="job_explorer_search",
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
