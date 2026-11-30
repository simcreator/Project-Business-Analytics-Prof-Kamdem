# Data sources and dictionary

## 1. Public network (used for all network results)

Zachary's karate club network (Zachary, 1977). Ties between 34 members of a university karate club, recorded before the club split into two factions. It is loaded with `networkx.karate_club_graph()`, so no download is needed.

| Field | Type | Description |
|---|---|---|
| node id | string | K01 to K34 (renumbered from NetworkX's 0 to 33) |
| group | category | Faction the member joined after the split: "Mr. Hi" or "Officer" |
| edge | pair of ids | A tie of social interaction outside club meetings |

Citation: Zachary, W. W. (1977). An information flow model for conflict and fission in small groups. *Journal of Anthropological Research, 33*(4), 452–473. https://doi.org/10.1086/jar.33.4.3629752

## 2. Our survey, Round 1 (attitude toward AI)

File: `processed/round1_ai_attitude.csv`. Collected by the team; consent statement at the start of the survey; names removed.

| Field | Type | Description |
|---|---|---|
| id | string | Anonymous respondent ID, P01 to P20 |
| ai_is_bad_rating | integer 1 to 5 | Agreement with "AI is bad" (5 = strongest agreement) |

## 3. Our survey, Round 2 (who students know and would ask for career advice)

File: `processed/round2_connections.csv`, one row per student. Names of students are replaced with S01 to S25 and the six peer contacts with M1 to M6 before the file is added.

| Field | Type | Description |
|---|---|---|
| id | string | Anonymous student ID, S01 to S25 |
| survey_date | date | Date the student answered |
| major | string | Student's major |
| knows_M1 ... knows_M6 | 0 / 1 | 1 if the student knows that contact |
| advice_M1 ... advice_M6 | 0 / 1 | 1 if the student would ask that contact for career advice |

## Privacy rules

- Raw exports with names go in `raw/`, which `.gitignore` excludes. They are never committed.
- The name-to-ID key is kept offline by the survey lead and deleted at the end of the project.
