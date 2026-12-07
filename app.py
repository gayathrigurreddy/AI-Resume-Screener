
import streamlit as st
import re

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Screener")

st.title("AI Resume Screener")
st.write("Compare your resume with a job description.")

resume_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "Enter Job Description"
)

# Common technical skills
skills = [
    "Java",
    "Python",
    "C",
    "C++",
    "C#",
    "HTML",
    "CSS",
    "JavaScript",
    "SQL",
    "MySQL",
    "DBMS",
    "Excel",
    "Power BI",
    "Tableau",
    "Machine Learning",
    "Data Analytics",
    "Data Science",
    "React",
    "Node.js",
    "Git",
    "GitHub",
    "AWS",
    "Communication",
]

def find_skills(text):
    found_skills = []

    for skill in skills:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text, re.IGNORECASE):
            found_skills.append(skill)

    return found_skills


if st.button("Screen Resume"):

    if resume_file is None or not job_description.strip():
        st.warning(
            "Please upload a resume and enter a job description."
        )

    else:
        reader = PdfReader(resume_file)

        resume_text = ""

        for page in reader.pages:
            resume_text += page.extract_text() or ""

        if not resume_text.strip():
            st.error("Could not extract text from this PDF.")

        else:
            documents = [resume_text, job_description]

            vectorizer = TfidfVectorizer()
            vectors = vectorizer.fit_transform(documents)

            score = cosine_similarity(
                vectors[0:1],
                vectors[1:2]
            )[0][0] * 100

            resume_skills = find_skills(resume_text)
            job_skills = find_skills(job_description)

            matched_skills = [
                skill for skill in job_skills
                if skill in resume_skills
            ]

            missing_skills = [
                skill for skill in job_skills
                if skill not in resume_skills
            ]

            st.subheader("Screening Result")

            st.metric(
                "Resume Match Score",
                f"{score:.2f}%"
            )

            st.subheader("Matched Skills")

            if matched_skills:
                st.success(", ".join(matched_skills))
            else:
                st.info("No matching skills found.")

            st.subheader("Missing Skills")

            if missing_skills:
                st.warning(", ".join(missing_skills))
            else:
                st.success("No missing skills found.")

            st.success("Resume analyzed successfully!")
