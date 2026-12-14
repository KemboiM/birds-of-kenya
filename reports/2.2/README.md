# Version 2.2 (547 species, retrained on 2.1's photo lists)

Version 2.2 repeats 2.1's training on the same 547 species and the same train, validation
and test photo lists (`splits/*_birds_2.1.txt`), after the photos and box annotations were
restored from GBIF. It gives the project a trainable model file again, and it is the
starting point for later versions.

| | |
|---|---|
| Species | 547 (same list and order as 2.1) |
| Photos | 2.1's split; 7,746 test photos (69 fewer than 2.1, after photos with no usable bird were excluded) |
| Model | MobileNetV2 (ImageNet weights), trained on the boxed birds, top layers fine-tuned |
| Command | `python3 main.py --version 2.2 --min-images 10 --from-annotations --split-from 2.1 --exclude data/annotations/exclude.csv --epochs 10 --fine-tune-epochs 10` |

## Results on the test photos

| Metric | 2.1 | 2.2 |
|---|---:|---:|
| Accuracy | 60.8% | 61.2% |
| Top-5 accuracy | 80.4% | 81.5% |
| Macro F1 | 49.4% | 49.3% |
| Weighted F1 | 59.9% | 60.4% |
| Misclassified test photos | 3,065 | 3,005 |

The two versions perform about the same. Recall went up for 204 species and down for 192.
Six species with 15 or more test photos lost more than 20 points of recall, led by the
African Hoopoe (59% to 18%), which is mostly confused with the Eurasian Hoopoe in both
directions. The promotion rules in [docs/pipelines.md](../../docs/pipelines.md) allow no such
drop (2.1 was accepted with one), so 2.2 is not promoted and 2.1 stays in use in the phone app.

## Next

Most of the remaining hoopoe errors are between two forms that many checklists treat as
one species. Merging them, or scoring either answer as correct, is the next change to test.
