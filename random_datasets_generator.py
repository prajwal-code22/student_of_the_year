import pandas as pd
import numpy as np

np.random.seed(42)

years = 10
students_per_year = 200

data = []

for year in range(1, years + 1):
    for student in range(1, students_per_year + 1):
        
        academic = np.random.randint(60, 100)
        eca = np.random.randint(50, 100)
        leadership = np.random.randint(50, 100)
        discipline = np.random.randint(60, 100)
        dancing = np.random.randint(40, 100)
        singing = np.random.randint(40, 100)
        handwriting = np.random.randint(50, 100)
        
        data.append([
            year,
            f"Y{year}_S{student}",
            academic,
            eca,
            leadership,
            discipline,
            dancing,
            singing,
            handwriting,
            0  # initially set all target to 0
        ])

df = pd.DataFrame(data, columns=[
    "Year", "Student_ID", "Academic", "ECA",
    "Leadership", "Discipline", "Dancing",
    "Singing", "Handwriting", "Target"
])

# Select Student of the Year (highest weighted score each year)
for year in range(1, years + 1):
    yearly_data = df[df["Year"] == year]
    
    scores = (
        0.4 * yearly_data["Academic"] +
        0.15 * yearly_data["ECA"] +
        0.15 * yearly_data["Leadership"] +
        0.1 * yearly_data["Discipline"] +
        0.1 * yearly_data["Dancing"] +
        0.05 * yearly_data["Singing"] +
        0.05 * yearly_data["Handwriting"]
    )
    
    winner_index = scores.idxmax()
    df.loc[winner_index, "Target"] = 1

# Save to CSV format
df.to_csv("student_of_year_5years.csv", index=False)

print(df.head())