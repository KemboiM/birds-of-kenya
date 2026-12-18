# Version 2.3 (546 labels, hoopoes trained as one): in use

Version 2.3 uses 2.1's photo lists and training settings, with one change: the African
Hoopoe (*Upupa africana*) and the Eurasian Hoopoe (*Upupa epops*) are trained as a single
label, "Hoopoe" (`Upupa_epops`). Many checklists treat them as one species, and in every
earlier version they were the most confused pair, in both directions.

| | |
|---|---|
| Labels | 546 (2.1's 547 species, with the two hoopoes merged) |
| Photos | 2.1's split; 7,746 test photos |
| Model | MobileNetV2 (ImageNet weights), trained on the boxed birds, top layers fine-tuned |
| Command | `python3 main.py --version 2.3 --min-images 10 --from-annotations --split-from 2.1 --exclude data/annotations/exclude.csv --merge Upupa_africana=Upupa_epops --epochs 10 --fine-tune-epochs 10` |

## Results on the test photos

| Metric | 2.1 | 2.2 | 2.3 |
|---|---:|---:|---:|
| Accuracy | 60.8% | 61.2% | **61.7%** |
| Top-5 accuracy | 80.4% | 81.5% | **81.8%** |
| Macro F1 | 49.4% | 49.3% | **50.0%** |
| Weighted F1 | 59.9% | 60.4% | **60.9%** |
| Misclassified test photos | 3,065 | 3,005 | **2,965** |

The merged Hoopoe label is right on 31 of its 40 test photos (78%); as two labels in 2.1,
about half of each hoopoe's photos went to the other. The hoopoes are no longer among the
most confused pairs. The most frequent mix-ups are now Superb vs Hildebrandt's Starling,
Grey-headed vs Parrot-billed Sparrow, African vs Plain-backed Pipit and the two oxpeckers.

## Promotion decision: promoted with a recorded exception

2.3 is better than 2.1 on accuracy, top-5 accuracy and macro F1, but it does not pass two
of the promotion rules ([promotion_decision.json](promotion_decision.json)):

- Four labels with 15 or more test photos lost more than 20 points of recall (one is
  allowed): Parrot-billed Sparrow (67% to 46%, 24 test photos), Pied Crow (67% to 46%,
  28), African Pipit (76% to 48%, 25) and Red-bellied Parrot (80% to 47%, 15).
- Accuracy on rare labels (20 or fewer training images) fell slightly: 41 of 208 test
  photos right, against 42 of 210 for 2.1.

These were accepted as run-to-run variation rather than a real step back. Version 2.2,
trained on exactly the same data and settings as 2.1, also had six labels lose more than
20 points of recall, so drops of this size happen between training runs on these small
per-species test sets. 2.3 replaces 2.1 in the phone app. The four labels above should be
watched in the next version.
