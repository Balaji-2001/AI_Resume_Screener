import pdfplumber
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

class ResumeScreener:
    def __init__(self):
        self.keywords = ['python', 'pytorch', 'tensorflow', 'scikit-learn', 'pandas', 'numpy', 
                         'langchain', 'transformers', 'huggingface', 'llm', 'rag', 'faiss', 
                         'chromadb', 'streamlit', 'docker', 'aws', 'sql', 'jupyter', 
                         'mlops', 'fastapi', 'git', 'github', 'nlp']
    
    def load_resume(self, file):
        file.seek(0)
        if 'pdf' in file.type:
            with pdfplumber.open(file) as pdf:
                return " ".join([p.extract_text() for p in pdf.pages])
        elif 'docx' in file.type:
            doc = docx.Document(file)
            return " ".join([para.text for para in doc.paragraphs])
        return file.read().decode('utf-8', errors='ignore')
    
    def score_resume(self, job_desc, resume_text):
        job_skills = [s for s in self.keywords if re.search(r'\b'+s+r'\b', job_desc.lower())]
        resume_skills = [s for s in self.keywords if re.search(r'\b'+s+r'\b', resume_text.lower())]
        
        matched = set(job_skills) & set(resume_skills)
        tfidf = TfidfVectorizer(stop_words='english')
        matrix = tfidf.fit_transform([job_desc, resume_text])
        sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        
        return {
            'score': min(int((len(matched)/max(len(job_skills),1)*40) + (sim*30) + 30), 100),
            'matched': list(matched),
            'missing': list(set(job_skills) - set(resume_skills)),
            'similarity': round(sim, 3),
            'preview': resume_text[:500]
        }