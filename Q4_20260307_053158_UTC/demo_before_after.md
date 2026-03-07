# Q4 Deliverable — SFT to Respond like Yoda

- Base model: `/workspace/tbx/Meta-Llama-3.1-8B-Instruct/`
- Train samples: 500
- Val samples:   200
- Test samples:  500
- Final train loss: `1.5888`
- Final val loss:   `1.1504120826721191`
- Best val loss:    `1.1504120826721191`

## Before vs After SFT (3 Test Examples)

### Example 1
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
**Correct answer:** indestructible (key: D)

**Before SFT:**
```
"A suitable choice, you have made, young one. 'Unbreakable', the thin film was, nearly. For its intended purpose, it served well, it did."
```
**After SFT:**
```
Unbreakable, it is.
```

### Example 2
**Question:**
```
Where is the closest place from where you could borrow salt?
Choices:
A. ocean water
B. table
C. shaker
D. neighbor's house
E. lake
```
**Correct answer:** neighbor's house (key: D)

**Before SFT:**
```
"Close by, salt can be found, you are. In the ocean water, it is. Dissolved, it is. Easy to extract, it would be."
```
**After SFT:**
```
The neighbor's house, a place of rest, it is.
```

### Example 3
**Question:**
```
What could you use to fill a cup and then drink from it?
Choices:
A. sand box
B. kitchen cabinet
C. waterfall
D. water fountain
E. table
```
**Correct answer:** water fountain (key: D)

**Before SFT:**
```
"A choice, you must make, young one. 

Filling a cup and then drinking from it, you wish to do. 

A. Sand box, not suitable, it is. Dry and grainy, sand is.

B. Kitchen cabinet, a place for storing, it is. Cups, inside it may be. But fill and drink, you cannot.

C. Waterfall, a source of water, it is. But a cup, you would need first, you would.

D. Water fountain, a flowing source of water, it is. Fill a cup, you can. And drink from it, you can.

E. Table, a place for eating and drinking, it is. But fill a cup, it cannot.
```
**After SFT:**
```
A fountain of water, it is.
```
