import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# Load / prepare your data

data = pd.read_csv("game.csv")

# Clean game names to avoid mismatches
data = data.copy()
data["game"] = (
    data["game"].astype(str)
                 .str.strip()
                 .str.replace(r"\s+", " ", regex=True)
)
'''
data = data.copy()
Makes a copy of the DataFrame so that we don’t modify the original 
one by accident (a safe practice in Pandas).
data["game"].astype(str)
Ensures that the "game" column is treated as text.
Sometimes, datasets load with mixed types (numbers, NaN, etc.),
so we convert everything into string.
.str.strip()
Removes any extra spaces at the start or end of each game name.
Example: " Halo " → "Halo"
.str.replace(r"\s+", " ", regex=True)
Replaces multiple spaces (like double/triple spaces, tabs, etc.) with a single space.
Example: "Call of Duty    " → "Call of Duty"
'''
# Pivot (mean if duplicate userId+game)
user_item_matrix = data.pivot_table(index="userId", columns="game",
                                    values="rating", aggfunc="mean")
#If user1 has two ratings a and 5 it takes 4.5 as average bcoz of aggfunc='mean'

user_item_matrix = user_item_matrix.sort_index(axis=1)
user_item_matrix_filled = user_item_matrix.fillna(0)

# Item–item cosine similarity
item_similarity = cosine_similarity(user_item_matrix_filled.T)
item_similarity_df = pd.DataFrame(item_similarity,
                                  index=user_item_matrix_filled.columns,
                                  columns=user_item_matrix_filled.columns)

# Popularity (global mean rating)
game_popularity = data.groupby("game")["rating"].mean()
popularity_norm = game_popularity / game_popularity.max()

# -----------------------------------------
# Hybrid recommender 
'''
What this function is
A hybrid recommender that blends:
Item-based collaborative filtering (similar-items weighted by the user’s own
                                    ratings), and
Item popularity (so even with sparse history, you get sensible picks).
The blend is controlled by alpha:
alpha = 1.0 → only item-similarity
alpha = 0.0 → only popularity
default 0.7 → 70% similarity signal + 30% popularity

Assumed inputs
user_item_matrix_filled: rows = users, columns = items (games). 
Values are ratings or implicit scores; 0 means “not interacted”.
item_similarity_df: square matrix (DataFrame) with the same items 
as index/columns; entry (i, j) is similarity between item i and item j.
popularity_norm: a Series indexed by items, already normalized to [0, 1] (or at least comparable scale).
alpha: blending weight in [0, 1].

Hybrid Recommendation Example (Vector-Based)

We want to compute recommendations for User U1 using a hybrid approach:

Item-based collaborative filtering (CF)

Popularity blending
Step 1: User’s Ratings Vector

User U1 has rated two games:

UserRatings=[FIFA14=5,GTA=4]

Length = 2 because U1 rated 2 games.
Item Similarity Matrix (restricted to rated items)

We look at candidate items the user has NOT rated (COD, NFS, Minecraft).
For each candidate, we check similarity with the 2 rated items (FIFA14, GTA).
| Candidate Item | Sim(FIFA14) | Sim(GTA) |
| -------------- | ----------- | -------- |
| COD            | 0.9         | 0.2      |
| NFS            | 0.7         | 0.8      |
| Minecraft      | 0.1         | 0.3      |
ItemSimMatrix=
​COD:NFS:Minecraft:​[0.9,0.2][0.7,0.8][0.1,0.3]​
​Shape = (3 candidates × 2 rated items).
Step 3: Weighted Scores (dot product)

We compute:

UserRatings
WeightedScores(i)=SimVec(i)XUserRatings

That is, dot product of each row with [5,4].
COD:
[0.9,0.2]⋅[5,4]=0.9∗5+0.2∗4=5.3
NFS:
[0.7,0.8]⋅[5,4]=0.7∗5+0.8∗4=6.7
Minecraft: 
[0.1,0.3]⋅[5,4]=0.1∗5+0.3∗4=1.7

Step 4: Normalize CF Scores

Divide by max (6.7):

COD: 

5.3/6.7=0.79

NFS: 
6.7/6.7=1.0

Minecraft: 
1.7/6.7=0.25

So:
CF_Norm=[COD=0.79,NFS=1.0,Minecraft=0.25]

Step 5: Popularity Vector (pre-computed, normalized)

Suppose popularity scores are:

Pop_Norm=[COD=0.8,NFS=0.6,Minecraft=0.9]
Example Calculation

Suppose we have 100 users in total, and interactions look like this:
| Item      | #Users Played | Popularity (raw) | Normalized |
| --------- | ------------- | ---------------- | ---------- |
| COD       | 80            | 80               | 0.8        |
| NFS       | 60            | 60               | 0.6        |
| Minecraft | 90            | 90               | 0.9        |

Pop_Norm=[COD=0.8,NFS=0.6,Minecraft=0.9]

Step 6: Hybrid Combination (α = 0.7)

Final score:

Hybrid(i)=0.7⋅CF_Norm(i)+0.3⋅Pop_Norm(i)

COD: 
0.7∗0.79+0.3∗0.8=0.793

NFS: 
0.7∗1.0+0.3∗0.6=0.88

Minecraft: 
0.7∗0.25+0.3∗0.9=0.445

So:

FinalScores=[COD=0.793,NFS=0.88,Minecraft=0.445]
Step 7: Ranking

Sort descending:

NFS (0.88)

COD (0.793)

Minecraft (0.445)

Recommended order for U1: NFS → COD → Minecraft


'''
# -----------------------------------------
#Creates a function to return top-N (default 5) recommendations for a given user by hybrid scoring.
def get_hybrid_recommendations(user_id, num_recommendations=5, alpha=0.7):
    if user_id not in user_item_matrix_filled.index:
        raise ValueError(f"user_id {user_id} not found in data.")
        #Safety check: fail fast if the user isn’t in the matrix.

    user_ratings = user_item_matrix_filled.loc[user_id]
    #Fetch this user’s entire rating row (a Series: index=items, values=ratings).
    rated_games = user_ratings[user_ratings > 0].index.tolist()
    #Identify items the user has actually interacted with. 
    #Here “> 0” implies implicit-positive or explicit rating. (If you have negatives, you might adjust this logic.)

    weighted_scores = np.zeros(len(item_similarity_df), dtype=float)
    #Prepare an accumulator (vector) for the item-based CF score
    #over all items. Length = number of items.
    

    for game in rated_games:
        if game not in item_similarity_df.columns:
            continue
        sim_vec = item_similarity_df[game].values
        weighted_scores += user_ratings[game] * sim_vec
        
        #Core logic (item-based CF):
        #For each game the user liked/rated:
        #Get its similarity vector to every item (sim_vec).
        #Add to the accumulator.
        #This is effectively a weighted sum of similar-items,
        #i.e., score(item) = Σ_{rated r} rating(user, r) * sim(item, r).
        #Multiply that vector by how strongly the user liked 
        #that game (user_ratings[game]).
        #Add to the accumulator.
        #This is effectively a weighted sum of similar-items,
        #i.e., score(item) = Σ_{rated r} rating(user, r) * sim(item, r).
             

    # Convert to Series
    item_scores = pd.Series(weighted_scores, index=item_similarity_df.index)
    #Turn the accumulated numpy array into a labeled Series (index = items), so later ops are easier.
    # Drop already rated games
    item_scores = item_scores.drop(rated_games, errors="ignore")
    #You typically don’t recommend items the user has already rated. So remove them.

    # Normalize item-based scores
    if item_scores.max() > 0:
        item_scores_norm = item_scores / item_scores.max()
    else:
        item_scores_norm = item_scores
    #Normalize to [0, 1] by dividing by the maximum
    #(only if there’s a positive max). This keeps the scale comparable 
    #to popularity_norm for a clean blend.
    # Align popularity
    pop_aligned = popularity_norm.reindex(item_scores_norm.index).fillna(0)
    #Make sure the popularity vector has exactly the same items 
    #in the same order as item_scores_norm. Missing items get 0 
    #popularity.
    # Blend scores
    final_scores = alpha * item_scores_norm + (1 - alpha) * pop_aligned
    #Hybrid score = convex combination of (normalized item-based score) and (popularity).
    # Return top-N
    return final_scores.sort_values(ascending=False).head(num_recommendations)

# ---------------------------
# Example: User 3
# ---------------------------
print("Hybrid Recommendations for User 3:")
print(get_hybrid_recommendations(user_id=3, num_recommendations=5, alpha=0.7))
