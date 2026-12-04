# Handwriting Recognition: CNN + CRNN

A ready-to-use handwriting recognition system that reads:

| Task | Model | Training data | Result |
|---|---|---|---|
| Single **digits** | CNN | MNIST | **99.69%** test accuracy |
| Single **characters** (0-9, A-Z, a-z) | CNN + test-time augmentation | EMNIST *balanced* (47 classes) | **89.49%** test accuracy (published best for this split is about 90-91%) |
| **Words / sentences / paragraphs** | CRNN (CNN + BiLSTM + CTC) + dictionary decoding | Synthetic handwritten lines (EMNIST glyphs + handwriting fonts) | **0.9% CER, 96.4% word accuracy** on held-out handwriting (`evaluate.py`: unseen handwriting font as clean scans, phone photos and thick pen strokes, plus unseen EMNIST writers) |

Trained models are included in `models/`, so you can run predictions right away.

## Quick start

```powershell
pip install -r requirements.txt
python app.py          # opens Handwriting Studio at http://127.0.0.1:7860
```

### Handwriting Studio (web interface)
* **Draw** with mouse, touch or stylus (pressure-sensitive) on ruled paper, or
  **drop / paste / open a photo** of handwriting.
* **Live recognition** shortly after you lift the pen. Four modes: Sentence (CRNN),
  Characters (segment + CNN), Letter (EMNIST), Digit (MNIST).
* Each word is **underlined by confidence** (green, amber, red). Words fixed by
  the dictionary are marked with a sparkle. **Click any word** to see the alternatives
  with their probabilities, pick one, or type a correction.
* **Under the hood**: the binarised image with detected lines and characters,
  per-character confidence bars, and model accuracy figures.
  *Show detection* draws the boxes over your writing.
* Copy, read aloud, or download the text. History of recent recognitions.
* **Challenge** game: write the word shown and the model checks it.
* Shortcuts: `Enter` recognise, `Esc` clear, `Ctrl+Z` / `Ctrl+Y` undo / redo,
  `P` / `E` pen / eraser, `1`-`4` switch mode.

### Command line
```powershell
python predict.py samples/paragraph_photo.png --mode all --debug boxes.png
python predict.py samples/sentence.png --no-dict             # without dictionary decoding
python predict.py samples/char_A.png --mode char             # top-5 characters
python predict.py samples/digit_7.png --mode char --digits   # MNIST digit model
python evaluate.py --show 10                                 # accuracy benchmark
```

Python API:

```python
from hwr.recognizer import HandwritingRecognizer

r = HandwritingRecognizer()
r.recognize_char("letter.png")         # [('A', 0.98), ('H', 0.01), ...]
r.recognize_segmented("word.png")      # 'Hello'   (image processing + CNN)
r.recognize_text("page.jpg")           # 'The quick brown fox\n...'   (CRNN)
```

Every method takes a file path, a numpy array or a PIL image.

## How it works

### 1. Image processing (`hwr/preprocess.py`)
Photos and scans are turned into the format the networks were trained on
(white ink on black, like MNIST):

1. **Grayscale**, then **invert** when the page is light.
2. **Illumination flattening** with a morphological top-hat. The background
   (shadows, uneven light) is estimated by an opening whose kernel is 4x the
   measured stroke width, then subtracted. Strokes of any thickness survive; a
   fixed-size blur would hollow out thick marker or mouse strokes.
3. Gaussian denoise, then **Otsu binarisation**.
4. **Speckle removal** (drops tiny connected components).
5. **Deskew** by searching the rotation that maximises the variance of the
   horizontal projection profile.
6. **Segmentation**:
   * lines: horizontal projection profile; small bands (descender tails, dots)
     are attached to the nearest real line;
   * characters: connected components; dots and accents join the letter below
     them, and overlapping broken strokes are merged;
   * words: gaps wider than a threshold relative to character height.
7. **Normalisation**:
   * characters: stroke-width normalisation (distance transform + dilate/erode),
     fit into 24x24 (EMNIST) or 20x20 + centre-of-mass centring (MNIST), on a 28x28 canvas;
   * lines: crop, pad, resize to height 32 keeping the aspect ratio.

`--debug out.png` saves the line and character boxes found.

### 2. CNN character classifier (`hwr/models.py: CharCNN`)
```
[conv3x3-BN-ReLU] x2 (32) -> maxpool -> [conv-BN-ReLU] x2 (64) -> maxpool
-> conv-BN-ReLU (128) -> maxpool -> FC 256 -> dropout -> softmax(classes)
```
Trained with AdamW, a one-cycle learning rate, label smoothing and on-the-fly
augmentation (rotation, scale, shear, shift, stroke thickening/thinning).

### 3. CRNN for words and sentences (`hwr/models.py: CRNN`)
```
image 1x32xW -> 7-layer CNN -> feature map Cx1x(W/4) -> sequence of W/4 frames
-> 2-layer bidirectional LSTM -> per-frame softmax over 62 chars + space + blank
-> CTC loss (training) / dictionary-aware CTC decoding (inference)
```
CTC removes the need for character-level positions: the network reads a
whole line, so joined or touching letters, which defeat character
segmentation, are handled.

**Training data**: real line datasets such as IAM need registration, so
`hwr/data.py` makes unlimited synthetic handwritten lines from EMNIST
*byclass* glyphs. EMNIST scales every letter to the same size, so the
generator rescales lowercase letters to a realistic x-height, places them on
a baseline (ascenders *b d f h k l t*, descenders *g j p q y*), varies
spacing and jitter, then applies slant, rotation, stroke and blur
augmentation. When handwriting-style fonts are installed (Windows ships
Segoe Print, Segoe Script, Lucida Handwriting, MV Boli, Bradley Hand...),
extra lines are rendered with them and passed through the same `to_ink`
pre-processing as real photos, which adds writing-style variety.
**Ink Free is never used for training**: the `samples/` images use it, so they
test unseen handwriting. Validation uses glyphs from the EMNIST **test**
split, written by people not seen in training.

Sentence text mixes real English words (sampled by frequency from the
bundled 30k-word list), names, numbers and random letter strings, so the model
learns English letter patterns but still reads characters one by one.

The shipped model was trained in three stages: 4 epochs on EMNIST lines, 7
epochs on EMNIST and font lines, then 8 epochs with English word statistics and
thick marker strokes added
(`--resume models/crnn.pt --epochs 8 --samples 12000 --font-ratio 0.6 --lr 8e-4`).

| Held-out benchmark (`python evaluate.py`) | CER | word accuracy |
|---|---|---|
| Unseen font, clean scan | 0.16% | 99.2% |
| Unseen font, phone photo | 0.16% | 99.2% |
| Unseen font, thick pen / mouse strokes | 0.16% | 99.2% |
| Unseen EMNIST writers | 3.15% | 88.2% |
| **All** | **0.91%** | **96.4%** |

### 4. Dictionary-aware decoding (`hwr/lexicon.py`)
Greedy CTC takes the best character in each frame, so one bad frame gives
"guick" instead of "quick". The decoder instead:
1. finds dictionary words within edit distance 2 of each word it read, using a
   SymSpell-style deletion index over 30k English words (about 1 ms per word);
2. **rescores each candidate with the CRNN's own CTC likelihood** over that
   word's frames, plus a word-frequency prior:
   `score = log P_ctc(word | frames) + 0.3 * log P(word)`;
3. runs a small dynamic program that can **join pieces split by a false
   space** ("to morrow" becomes "tomorrow"), weighing how strongly the network
   saw a space against the dictionary.

The image has to support a correction, so numbers, names and unusual words
are kept as read. The alternatives and their probabilities are returned for
each word (the web UI shows them when you click a word).

### 5. Segment + CNN mode
Characters segmented with image processing are each classified by the
EMNIST CNN. EMNIST-*balanced* merges look-alike letters (c/C, o/O, i/I...),
so a context step restores case and fixes letter-like digits from the rest of
the word (`hwr/recognizer.py: fix_case`). Single-letter mode averages
predictions over 6 slightly rotated, scaled, shifted and thickened copies
(test-time augmentation).

## Training your own models

```powershell
python train_cnn.py --dataset mnist --epochs 6
python train_cnn.py --dataset emnist-balanced --epochs 8
python train_cnn.py --dataset emnist-byclass --epochs 8     # 62 case-sensitive classes
python train_crnn.py --epochs 16                # --font-ratio 0 disables font lines
```
Datasets download automatically into `data/` (EMNIST is about 560 MB). A GPU is
used when available; on an 8-core laptop CPU, the CNN takes about 2 min per
MNIST epoch and the CRNN about 10 min per epoch.

### Fine-tuning the CRNN on real handwriting (IAM or your own)
Make a TSV with one line per image: `relative/path.png<TAB>transcription`.
```powershell
python train_crnn.py --real iam/train.tsv --real-val iam/val.tsv --resume models/crnn.pt --epochs 10
```
Characters outside the alphabet (punctuation) are dropped from labels.

## Project layout
```
hwr/
  preprocess.py   image processing + segmentation + normalisation
  models.py       CharCNN, CRNN, CTC decoding, checkpoint I/O
  data.py         MNIST/EMNIST loaders, augmentation, synthetic line generator, IAM-style loader
  charsets.py     label maps
  lexicon.py      dictionary-aware CTC decoding (SymSpell index + CTC rescoring)
  words_en.tsv    30k English words with frequencies (from pyspellchecker, MIT)
  recognizer.py   HandwritingRecognizer (high-level API)
train_cnn.py      train the character CNN
train_crnn.py     train the CRNN
predict.py        command-line recognition
evaluate.py       accuracy benchmark on held-out handwriting
app.py            Handwriting Studio web server (Flask)
web/              Handwriting Studio front-end (HTML / CSS / JS, works offline)
make_samples.py   regenerate samples/
models/           trained checkpoints
samples/          test images (handwriting fonts plus EMNIST test-writer lines)
```

## Limitations
* EMNIST *balanced* merges look-alike lower/upper case letters (c/C, o/O, s/S...),
  so single-character mode reports those as one class. The CRNN is case-sensitive
  and uses letter size and context.
* The CRNN has only seen synthetic lines. For neat handwriting it works
  well; for cursive or messy writing, fine-tune it on IAM or your own labelled lines.
* The dictionary is English only and has no word context: it picks the best
  word in isolation. A word n-gram model would also fix errors that are real
  words ("form" vs "from").
