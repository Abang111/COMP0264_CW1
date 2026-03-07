# Q3 Synthetic Dataset Examples (3)

- Source dataset: `commonsense_qa`
- Loaded offline from:
  - train: `/workspace/tbx/commonsense_qa/data/train-00000-of-00001.parquet`
  - val: `/workspace/tbx/commonsense_qa/data/validation-00000-of-00001.parquet`
- Train subset size: 500
- Validation subset size: 200
- Test subset size: 500
- Official test split: not used (no answerKey)
- Base model: `/workspace/tbx/Meta-Llama-3.1-8B-Instruct/`
- Adapter: `/workspace/tbx/Q2_records/Q2_llama31_8b_earlystop_20260306_172931_UTC/adapter/`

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
A lens for contact, wear you must.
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
A living room, it is. In the house, a place for rest, it serves.
```

## Example 3
**Question:**
```
Though the thin film seemed fragile, for it's intended purpose it was actually nearly what?
Choices:
A. indestructible
B. durable
C. undestroyable
D. indestructible
E. unbreakable
```
**Correct option label:** D

**Original answer:**
```
indestructible
```
**Yoda-style answer:**
```
Indestructible, it is. Unbreakable, forever.
```
