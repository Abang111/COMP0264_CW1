# Q3 Synthetic Dataset Examples (3)

- Source dataset: `commonsense_qa`
- Loaded offline from:
  - train: `/workspace/tbx/commonsense_qa/data/train-00000-of-00001.parquet`
  - val: `/workspace/tbx/commonsense_qa/data/validation-00000-of-00001.parquet`
- Train subset size: 500
- Validation subset size: 250
- Test subset size: 500
- Official test split: not used (no answerKey)

## Example 1
**Question:**
```
What could silicone get stuck to and cause irritation?
Choices:
A. contact lens
B. hardware store
C. artificial breasts
D. tube
E. home
```
**Correct option label:** A

**Original answer:**
```
contact lens
```
**Yoda-style answer:**
```
The contact lens, fit snugly on the eye, it does.
```

## Example 2
**Question:**
```
Where would you keep a rug near your front door?
Choices:
A. persia
B. desk
C. table
D. living room
E. hall
```
**Correct option label:** D

**Original answer:**
```
living room
```
**Yoda-style answer:**
```
The living room, a place to rest and relax.
```

## Example 3
**Question:**
```
Where would you store a pillow case that is not in use?
Choices:
A. kitchen cupboard
B. bedding store
C. england
D. drawer
E. bedroom
```
**Correct option label:** D

**Original answer:**
```
drawer
```
**Yoda-style answer:**
```
The drawer, pull it you must.
```
