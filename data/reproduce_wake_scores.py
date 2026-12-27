"""Rebuild the Wake Mapped road-design scores from the raw files.

What this does, in plain steps:
  1. Read the Wake County street segments and the NCDOT pedestrian/bicycle crashes.
  2. Attach each crash to its nearest street segment (within 40 m).
  3. Give every segment seven road facts (no crash history, no location).
  4. Train a random forest to tell segments that had a crash from those that did not,
     using 5 folds so no segment is ever scored by a model that saw its own answer.
  5. Turn the predicted probabilities into percentile ranks (0 to 100).

Inputs (JSON lists, one record per row), saved from the public services on 2026-11-22:
  wake_streets.json       Wake County street centerlines (needs OBJECTID, CLASSNAME, SPEED, ONE_WAY,
                          STATEROAD, length_m, lat, lon, lat0, lon0, lat1, lon1)
  wake_crashes.json       NCDOT non-motorist crashes for Wake County (needs lat, lon, CrashYear)
  wake_intersections.json list of [lat, lon] intersection points
Output: scores.csv with objectid and risk_percentile. On 2026-12-14 this matched the published
percentile for all 74,148 segments.
Needs: python 3, numpy, pandas, scipy, scikit-learn.
"""
import json, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

streets = pd.DataFrame(json.load(open('wake_streets.json')))
crashes = pd.DataFrame(json.load(open('wake_crashes.json')))
inter = np.array(json.load(open('wake_intersections.json')))
streets = streets[streets.length_m > 0].reset_index(drop=True)

LAT0 = 35.8  # flat-map conversion so distances come out in meters
def xy(lat, lon):
    return np.c_[(lon + 78.6) * 111320 * np.cos(np.radians(LAT0)), (lat - LAT0) * 110540]

mid = xy(streets.lat.values, streets.lon.values)
start = xy(streets.lat0.values, streets.lon0.values)
end = xy(streets.lat1.values, streets.lon1.values)
pts = xy(crashes.lat.values, crashes.lon.values)

# Step 2: nearest street segment for each crash (distance to the start-middle and middle-end pieces)
def dist_to_piece(p, a, b):
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + ab * t[:, None]), axis=1)
tree = cKDTree(mid)
_, cand = tree.query(pts, k=20)
best = np.full(len(crashes), -1); best_d = np.full(len(crashes), 1e9)
for j in range(20):
    i = cand[:, j]
    d = np.minimum(dist_to_piece(pts, start[i], mid[i]), dist_to_piece(pts, mid[i], end[i]))
    better = d < best_d
    best_d[better] = d[better]; best[better] = i[better]
matched = best[best_d <= 40]

# Step 3: the seven road facts
classes = pd.get_dummies(streets.CLASSNAME, prefix='c').astype(int)
streets['int150'] = [len(x) for x in cKDTree(xy(inter[:, 0], inter[:, 1])).query_ball_point(mid, 150)]
streets['dens300'] = [len(x) for x in tree.query_ball_point(mid, 300)]
facts = pd.concat([pd.DataFrame({
    'speed': streets.SPEED.fillna(25), 'oneway': (streets.ONE_WAY != 'BI').astype(int),
    'state': (streets.STATEROAD > 0).astype(int), 'len': streets.length_m.clip(upper=1000),
    'int150': streets.int150, 'dens300': streets.dens300}), classes], axis=1)

# Step 4: answer = "did any crash get matched to this segment (2007 to 2025)?"
y = streets.index.isin(matched).astype(int)
score = np.zeros(len(y))
for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(facts, y):
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features='sqrt', max_depth=10,
                                    class_weight='balanced', n_jobs=-1, random_state=0)
    forest.fit(facts.iloc[train], y[train])
    score[test] = forest.predict_proba(facts.iloc[test])[:, 1]

# Step 5: percentile rank among all segments
streets['risk_percentile'] = np.round(pd.Series(score).rank(method='average') / len(score) * 100).astype(int)
streets[['OBJECTID', 'risk_percentile']].rename(columns={'OBJECTID': 'objectid'}).to_csv('scores.csv', index=False)
print('wrote scores.csv with', len(streets), 'rows')
