#def recommend_jobs(role):
    
    #jobs = {
        #"Data Scientist": ["ML Engineer", "Data Analyst", "AI Engineer"],
        #"Web Developer": ["Frontend Developer", "Backend Developer"],
        #"HR": ["HR Manager", "Recruiter"],
        #"Mechanical Engineer": ["Design Engineer", "Production Engineer"]
   # }

    #return jobs.get(role, ["General Job Role"])
    
import pandas as pd

# Load dataset once
df = pd.read_csv("Database/resume_dataset.csv")

def recommend_jobs(role):
    
    # Get all unique roles
    unique_roles = df["JobRole"].unique()

    # Remove current role
    similar_roles = [r for r in unique_roles if r != role]

    # Return top 3 similar roles
    return similar_roles[:3]
