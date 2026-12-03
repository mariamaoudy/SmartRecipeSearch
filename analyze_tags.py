import pandas as pd
import ast
from collections import Counter

df = pd.read_csv("data/recipes_clean.csv")

print("Colonnes :", df.columns.tolist())

tags = Counter()

for value in df["tags"].dropna():
    tags.update(set(ast.literal_eval(value)))

print("\nTags liés à la durée :")

for tag, count in tags.most_common():
    if "minute" in tag or "hour" in tag or "time" in tag:
        print(tag, ":", count)

duration_tags = {
    "15-minutes-or-less",
    "30-minutes-or-less",
    "60-minutes-or-less",
    "4-hours-or-less"
}

combinations = Counter()

for value in df["tags"].fillna("[]"):
    recipe_tags = set(ast.literal_eval(value))
    found = recipe_tags & duration_tags
    combinations[tuple(sorted(found))] += 1

print("\nCombinaisons des tags de durée :")

for combination, count in combinations.most_common():
    print(combination, ":", count)