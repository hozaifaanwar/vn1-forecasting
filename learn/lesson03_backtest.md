# Lesson 3 — Backtest over many origins, and the leakage test

Notebook: `learn/03_backtest.ipynb` (vn1 kernel). Code tested on the real data on 2026-12-05.

**Why:** Lesson 2 scored one origin. One origin can mislead: in VN1 Phase 1 our backtest
winner lost on the real actuals (D013), and one season-matched fold was not enough to rank
ingredients (D018). A leak (a model that sees the future) makes a model look better than it is.

## Step 1 — setup

Copy into the first cell: the Lesson 2 setup (imports, `read_weekly`, `hist`, `Y`,
`vn1_score`, `H = 13`) and your `benchmarks(Y, o)` function.

## Step 2 — tiny practice: what does each origin see?

```python
# Tiny: one series with values 1..12, horizon 2, three origins
tiny = np.arange(1, 13)[None, :]
h = 2
last = tiny.shape[1] - 1                       # last column index = 11
for o in [last - h*k for k in (3, 2, 1)]:      # origins 5, 7, 9
    print(o, "train:", tiny[0, :o+1], "test:", tiny[0, o+1:o+1+h])
```

Each origin trains on everything up to `o` and is scored on the next `h` weeks.
The test windows do not overlap, and the last one ends at the last known week.

## Step 3 — score every benchmark at four origins (fill the TODOs)

The four origins are 13, 26, 39 and 52 weeks before the last known week (2024-01-01).
The one 52 weeks back (2023-01-02) is the same season as the Phase 2 forecast.

```python
L = Y.shape[1] - 1                                   # last known week (2024-01-01)
origins = [L - 13*k for k in (4, 3, 2, 1)]           # 2023-01-02, -04-03, -07-03, -10-02

rows = []
for o in origins:
    actual = ____                                    # TODO 1: the 13 weeks after o
    for name, f in benchmarks(Y, o).items():
        rows.append({"origin": str(hist.columns[o].date()),
                     "model": name,
                     "score": ____})                 # TODO 2: VN1 score
tab = pd.DataFrame(rows).pivot(index="model", columns="origin", values="score")
tab.round(3)
```

Check: 5 rows × 4 columns; naive at 2023-01-02 = 0.695.

## Step 4 — mean, season-weighted mean, rank per origin

```python
w = np.array([2.0, 1, 1, 1])                         # the season-matched origin counts double
tab["mean"]  = tab.iloc[:, :4].mean(axis=1)
tab["wmean"] = (tab.iloc[:, :4] * w).sum(axis=1) / w.sum()
print(tab.sort_values("wmean").round(3))
print(tab.iloc[:, :4].rank())                        # 1 = best at that origin
```

## Step 5 — leakage test

Hide the future (set it to NaN). An honest forecast must not change.

```python
def leak_check(fn, Y, o):
    """True for every model whose forecast changes when the weeks after o are hidden."""
    Y2 = Y.astype(float).copy()
    Y2[:, o+1:] = np.nan
    A, B = fn(Y, o), fn(Y2, o)
    return {name: not np.array_equal(A[name], B[name]) for name in A}

leak_check(benchmarks, Y, origins[0])                # expect: all False
```

Now two broken models, to see the test catch them:

```python
def buggy(Y, o):
    return {"ma4_offbyone": np.repeat(Y[:, o-2:o+2].mean(axis=1, keepdims=True), H, axis=1),
            "cheat":        np.repeat(Y[:, o+1:o+1+H].mean(axis=1, keepdims=True), H, axis=1)}

o = origins[0]
print(leak_check(buggy, Y, o))                                       # expect: both True
print({k: round(vn1_score(Y[:, o+1:o+1+H], f), 3) for k, f in buggy(Y, o).items()})
```

## Prediction (write before Step 3)

Over the four origins, which benchmark has the best season-weighted mean: naive, ma4 or ma13? Why?
