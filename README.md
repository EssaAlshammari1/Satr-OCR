# ESSA reader

Reads Arabic and English text, tables and charts from pictures and PDF files, printed or handwritten.
The model is a convolutional neural network (CNN) built and trained from scratch: no pretrained weights and no outside service. Everything runs on this PC.

## Everyday use

| Double-click | What it does |
|---|---|
| `start_website.bat` | Opens the website at http://127.0.0.1:5000 |
| `train_from_scratch.bat` | Trains the CNN again on every original dataset (about 3 hours). Not needed for new data |
| `setup.bat` | Only for a new PC, or to repair the installation |

## What it finds on a page

| On the page | What you get |
|---|---|
| Text, also in columns | The lines in reading order |
| Tables, with or without lines, also with merged cells | A table you can correct, copy, or save for Excel |
| Bar, line and pie charts | The chart and a table with its values |
| Logos, photos, stamps | The picture, and any clear text in it |
| A photo of a paper on a desk | The paper is cut out and straightened first |

Chart values are measured from the picture against the numbers on the axis, so they are close but not exact. If the values are printed in the chart, those are used.
Finding tables and charts needs no training. Teaching the model improves the text inside them.

## Add new data

The model keeps what it already knows and learns only the new examples, so this takes minutes, not hours. There are two ways.

**On the website:** open Teach the model, then

- drop a folder or a zip, or
- paste a Kaggle or Hugging Face dataset link, or
- drop loose pictures. The model fills in what it reads, and you fix the mistakes.

Look at the examples under Your data, then choose **Teach the model**.

**In code:** put links, folders or zips in the list in `add_data.py` and run it.

How to say what each picture shows, when you have many:

```
my pictures/
    مرحبا/1.png  2.png        each folder is named after the text in its pictures
    hello/1.png
```

or put all pictures in one folder with a `labels.csv` that has two columns, `file,text`.
Each picture should show one line, word or character. Arabic and English only; anything else is left out.

What happens when it learns:

- New examples are mixed with a small share of the old data, because a neural network forgets what it stops seeing.
- The new model is used only if it reads your new data at least as well as before and hasn't got clearly worse at anything else. The one before it is kept as `models/previous.pt`.
- After `train_from_scratch.bat`, your own data counts as new again. Choose Teach the model once to put it back.

Corrections you save under Read are new examples too. They are stored in `my_data`; added datasets are in `C:\Users\<you>\essa-ocr\added`.

## The original datasets

They are listed in `ocr/download.py` and are already downloaded to `C:\Users\<you>\essa-ocr\datasets`, one folder each. On a new PC, run `python get_data.py`.

Three document datasets were added later:

| Folder | What it is | Used for |
|---|---|---|
| `arabic_document_atlas` | Pages from 40 old printed Arabic books | Teaching. The lines are under Your data on the website as "Arabic book pages" |
| `arabic_official_documents` | 842 photos of official documents | Trying the reader. They come without their text, so the model can't learn from them |
| `arabic_documents_pdf` | 127 PDF pages of an Arabic textbook | Trying the reader, for the same reason |

The complete book collection is 172 GB. To take more of it, raise `ATLAS_PARTS` in `ocr/download.py` (about 0.1 GB each), remove "Arabic book pages" on the website and run `python get_data.py`. At most about 40,000 lines are used at a time.

## How it works

1. `ocr/documents.py` turns each PDF page into a picture.
2. `ocr/image.py` removes shadows, straightens the page and finds the lines of text.
3. `ocr/layout.py` works out what is text, a table, a chart or a picture, and `ocr/charts.py` measures the charts. These are rules, not a trained model.
4. `ocr/model.py` is the CNN. It scans a line from left to right and gives a score for every character at each step.
5. `ocr/text.py` puts the characters in reading order, because Arabic runs right to left and English and numbers left to right.

Training code is in `ocr/train.py`, each dataset is prepared in `ocr/data.py`, and the website is in `web`.
Large files are kept in `C:\Users\<you>\essa-ocr`, outside OneDrive.

## Good to know

- Clear printed text works best. Handwriting is harder, and unusual handwriting will have mistakes.
- Sideways, upside-down or strongly curved pages are not handled.
- Charts with striped or dotted bars, scatter plots, maps, flow charts and formulas are not turned into values. They usually stay a picture.
- Arabic vowel marks (tashkeel) are ignored.
- The IAM, KHATT and Muharaf handwriting datasets are for non-commercial use. Check their terms before using the trained model in a product.
