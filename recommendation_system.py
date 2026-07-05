"""
TASK 4: Recommendation System (Content-Based Filtering)
----------------------------------------------------------
Ye system movies ko unke "genres/tags" ke basis par compare karta hai.
Analogy: Har movie ka ek "fingerprint" banaya jata hai (genre words se),
fir jo movie tumhe pasand hai uske fingerprint se sabse zyada milte-julte
fingerprint waali movies recommend ki jaati hain.

Technique used: TF-IDF Vectorization + Cosine Similarity
(Content-Based Filtering)
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------------------------
# Step 1: Sample dataset (movie -> genres/tags)
# Real project mein ye CSV file se load hota hai (pd.read_csv)
# -------------------------------------------------
data = {
    "title": [
        "The Matrix", "Inception", "Interstellar", "The Dark Knight",
        "Toy Story", "Finding Nemo", "The Lion King", "Titanic",
        "The Notebook", "La La Land", "John Wick", "Mad Max: Fury Road",
        "Iron Man", "Avengers: Endgame", "Coco", "Shrek"
    ],
    "genres": [
        "sci-fi action thriller mind-bending",
        "sci-fi thriller mind-bending action",
        "sci-fi drama space adventure",
        "action crime thriller superhero",
        "animation family comedy adventure",
        "animation family adventure comedy",
        "animation family drama adventure",
        "romance drama tragedy",
        "romance drama",
        "romance musical drama",
        "action thriller crime revenge",
        "action adventure thriller post-apocalyptic",
        "action superhero sci-fi comedy",
        "action superhero sci-fi adventure",
        "animation family musical adventure",
        "animation family comedy adventure"
    ]
}

df = pd.DataFrame(data)


# -------------------------------------------------
# Step 2: TF-IDF Vectorization
# Har movie ke genre-text ko numbers (vector) mein convert karo
# -------------------------------------------------
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["genres"])

# -------------------------------------------------
# Step 3: Cosine Similarity Matrix
# Har movie ki har dusri movie ke saath similarity (0 to 1) nikalo
# -------------------------------------------------
similarity_matrix = cosine_similarity(tfidf_matrix)


def recommend(movie_title: str, top_n: int = 5):
    """Diye gaye movie se sabse similar top_n movies return karta hai."""
    # Movie title ka index dhundo (case-insensitive match)
    matches = df[df["title"].str.lower() == movie_title.lower()]

    if matches.empty:
        print(f"\n'{movie_title}' not found in database.")
        print("Available movies:", ", ".join(df["title"]))
        return

    idx = matches.index[0]

    # Us movie ki baaki sab movies ke saath similarity scores nikalo
    similarity_scores = list(enumerate(similarity_matrix[idx]))

    # Highest similarity pehle (khud ko exclude kar do)
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    similarity_scores = [s for s in similarity_scores if s[0] != idx][:top_n]

    print(f"\nBecause you liked '{df.loc[idx, 'title']}', you might also like:\n")
    for i, (movie_idx, score) in enumerate(similarity_scores, start=1):
        print(f"{i}. {df.loc[movie_idx, 'title']}  (similarity: {score:.2f})")


def main():
    print("=" * 55)
    print(" CONTENT-BASED MOVIE RECOMMENDATION SYSTEM")
    print("=" * 55)
    print("Available movies:")
    for i, title in enumerate(df["title"], start=1):
        print(f"  {i}. {title}")

    while True:
        print("\nType a movie name to get recommendations (or 'exit' to quit)")
        user_input = input("Movie: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        recommend(user_input, top_n=5)


if __name__ == "__main__":
    main()
