# CDL Player Prop Context (Example)

This file is a small sample "knowledge base" for Retrieval-Augmented Generation (RAG).
Add your own notes, feature definitions, and betting rules in this folder.

## Feature definitions
- **player_map1_kills**: Player kills in Map 1 for the match series.
- **player_map2_kills**: Player kills in Map 2 for the match series.
- **player_series_kills**: Total kills across the full series.
- **player_series_kd**: Series kill/death ratio (kills divided by deaths).
- **opponent_strength (1–10)**: A simple rating of opponent difficulty. Higher means tougher opponent.

## Interpretation guidelines (decision support)
- Higher **player_series_kd** generally supports higher hit probability, but matchup matters.
- Higher **opponent_strength** often reduces hit probability for kill props.
- **player_series_kills** is a coarse proxy for pace/impact across maps.
- Map-to-map kills can be noisy; use them as supporting evidence rather than absolute truth.

## Caveats
- These guidelines are not guarantees and are not financial advice.
- Always ensure the text context used for RAG was available *before* the match (time-safe).
