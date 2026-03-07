# Q3 Synthetic Dataset Examples (3)

- Source dataset (HF): `sentence-transformers/natural-questions` (config `pair`)

- Loaded offline from: `/workspace/tbx/natural-questions/pair/train-00000-of-00001.parquet`

- Split sizes: train=500, val=200, test=500


## Example 1
**Question:** how many bees does a queen bee produce

**Original answer:**
```
Queen bee Although the name might imply it, a queen bee does not directly control the hive. Her sole function is to serve as the reproducer. A well-mated and well-fed queen of quality stock can lay about 1,500 eggs per day during the spring build-upâ€”more than her own body weight in eggs every day. She is continuously surrounded by worker bees who meet her every need, giving her food and disposing of her waste. The attendant workers also collect and then distribute queen mandibular pheromone, a pheromone that inhibits the workers from starting queen cells.[7]
```
**Yoda-style answer:**
```
Directly control the hive, a queen bee does not. Her sole function, to serve as the reproducer, it is. A well-mated and well-fed queen of quality stock, about 1,500 eggs per day, lay, she can. During the spring build-up, more than her own body weight in eggs every day, she lays. Continuously surrounded by worker bees, she is. Every need, the workers meet, giving her food and disposing of her waste, they do. The attendant workers, queen mandibular pheromone collect and distribute, they do. A pheromone that inhib
```

## Example 2
**Question:** what are the giants in attack on titan

**Original answer:**
```
Attack on Titan Over 100 years before the beginning of the story on an alternate world, giant human-shaped creatures called Titans (巨人, Kyojin) suddenly appeared and nearly wiped out humanity, devouring them without remorse or reason. What remains of humanity now resides within three enormous curtain walls: the outermost is Wall Maria (ウォール・マリア, Wōru Maria); the middle wall is Wall Rose (ウォール・ローゼ, Wōru Rōze, sometimes pronounced like rosé) and the innermost is Wall Sheena (ウォール・シーナ, Wōru Shīna, alt. "Wall Sina"). Inside these walls, humanity has lived in uneasy peace for one hundred years; many people growing up without ever having seen a Titan. This all changes when one day, a giant 60-meter (200 ft)-tall Colossus Titan mysteriously appears after a strike of lightning and breaches the outer wall of the Shiganshina district, a town at Wall Maria, allowing the smaller Titans to invade the district. An Armored Titan smashes clean through the gate in Wall Maria, forcing humankind to abandon the land between Wall Maria and Wall Rose, evacuating the remaining population into the inner districts. The sudden influx of population causes turmoil and famine.
```
**Yoda-style answer:**
```
Over 100 years before the beginning of the story on an alternate world, giant human-shaped creatures called Titans, suddenly appeared and nearly wiped out humanity, devouring them without remorse or reason, they did. What remains of humanity now resides within three enormous curtain walls: the outermost is Wall Maria; the middle wall is Wall Rose, and the innermost is Wall Sheena. Inside these walls, humanity has lived in uneasy peace for one hundred years; many people growing up without ever having seen a Titan, they have. This all changes when one day, a giant 60-meter-tall Colossus Titan, mysteriously appears after
```

## Example 3
**Question:** lucknow congress session 1916 was presided over by—

**Original answer:**
```
Lucknow Pact Muhammad Ali Jinnah, then a member of the Congress as well as the League, made both the parties reach an agreement to pressure the British government to adopt a more liberal approach to India and give Indians more authority to run their country, besides safeguarding basic Muslim demands. Jinnah is seen as the mastermind and architect of this pact.[citation needed]
```
**Yoda-style answer:**
```
To pressure the British government to adopt a more liberal approach to India, and give Indians more authority to run their country, besides safeguarding basic Muslim demands, the Lucknow Pact, made both the parties reach an agreement, did. As a member of the Congress as well as the League, Muhammad Ali Jinnah, the mastermind and architect of this pact, is seen, he is.
```
