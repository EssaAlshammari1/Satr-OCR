# Satr OCR | سطر

Satr OCR reads Arabic and English. Its name is the Arabic word for "line", because the model reads a page line by line. Give it a picture or a PDF, and it gives you back the text, tables and chart values. It reads printed text and handwriting.

The text is read by a small convolutional neural network (CNN) trained from scratch, without pretrained weights. The trained model is included, and it all runs on your own computer through a local website.

<p align="center">
  <img src="docs/screenshot.png" width="760" alt="An Arabic report on the left. On the right, the text, table and bar chart values read from it.">
</p>

**بالعربية:** سطر برنامج يقرأ النص العربي والإنجليزي من الصور وملفات PDF، سواء كان مطبوعًا أو مكتوبًا بخط اليد، ويستخرج الجداول وقيم الرسوم البيانية. يعمل على جهازك، ويمكنك تصحيح أخطائه وتعليمه بيانات جديدة. الاستخدام مسموح للتجربة فقط، ولا يسمح باستخدامه في الشركات أو في عمل فعلي.

> **For testing only.** Company use and real work are not allowed. See the [licence](#licence).

## What it reads

| On the page | What you get |
|---|---|
| Text, also in columns | The lines in reading order |
| Tables, with or without lines, also with merged cells | A table you can correct, copy or save for Excel |
| Bar, line and pie charts | The chart and a table of its values |
| Logos, photos and stamps | The picture, and any clear text in it |
| A photo of a paper on a desk | The paper, cut out and straightened, then read |

## Install

You need Windows 10 or 11 and [Python 3.13](https://www.python.org/downloads/). An NVIDIA graphics card is optional: reading works without one, but training is much slower.

1. Choose **Code > Download ZIP** at the top of this page and unzip it, or clone the repository.
2. Double-click `setup.bat`. It installs the packages, including PyTorch, in `C:\Users\<you>\essa-ocr`.
3. Double-click `start_website.bat`. The website opens at http://127.0.0.1:5000.

Drop in a picture or PDF, or try one of the samples on the page.

## Teach it new data

The model keeps what it knows and learns from the new examples, so you don't have to train from the beginning.

- **Correct a page:** click any text the reader got wrong, fix it and save it.
- **Add pictures:** open **Teach the model** on the website, then drop in a folder or zip, or paste a Kaggle or Hugging Face dataset link.
- **Use code:** put your links, folders or zips in the list in `add_data.py` and run it.

Then choose **Teach the model**. `add_data.py` starts teaching by itself.

Each picture should show one line, word or character. To say what the pictures show, name each folder after its text:

```
my pictures/
    مرحبا/1.png
    مرحبا/2.png
    hello/1.png
```

You can also put all the pictures in one folder with a `labels.csv` that has two columns, `file,text`.

A neural network forgets what it stops seeing, so new examples are mixed with some of the original data. **The first time you teach it on a new computer, it downloads that data: about 2 GB, or about 10 GB once prepared.** The new model is used only if it reads your data at least as well as before and hasn't become clearly worse at anything else. The previous one is kept as `models/previous.pt`.

## Train from scratch

`train_from_scratch.bat` trains the CNN from random weights on all the original datasets. It takes about 3 hours on a GTX 1660 SUPER. You can close it and continue later.

## How it works

1. **Prepare the page.** PDF pages become pictures. Shadows are removed and tilted pages are straightened.
2. **Find the parts.** Image-processing rules, not a trained model, separate text, tables, charts and pictures.
3. **Read each line.** The CNN scans a line 64 pixels high and scores 133 characters at each step. It has 6.1 million parameters: residual 2D convolutions, then dilated 1D convolutions that look along the line. It is trained with CTC loss.
4. **Put the text in order.** Arabic runs right to left, and English and numbers run left to right, also when they are mixed on one line.
5. **Measure the charts.** Bars, lines and slices are measured against the numbers on the axis. If the values are printed on the chart, those are used.

| Path | What is in it |
|---|---|
| `ocr/model.py`, `ocr/train.py` | The CNN and its training |
| `ocr/image.py`, `ocr/documents.py` | Cleaning up pages and opening PDFs |
| `ocr/layout.py`, `ocr/charts.py` | Finding tables and charts, and measuring charts |
| `ocr/read.py` | Reading a whole page |
| `ocr/download.py`, `ocr/data.py` | Downloading and preparing the datasets |
| `web/` | The website |
| `models/current.pt` | The trained model (13 MB) |

## Accuracy

Character error rate on single lines kept out of training. Lower is better: 3% means about 3 wrong characters in 100.

| Test lines | Character error rate |
|---|---|
| Printed English, drawn from fonts | 0.8% |
| Printed Arabic, drawn from fonts | 3.1% |
| Arabic handwriting (KHATT) | 3.0%* |
| English handwriting (IAM) | 8.5% |
| Arabic handwritten pages | 9.2% |
| Old Arabic letters and manuscripts (Muharaf) | 14.9% |

\* Better than you should expect on other Arabic handwriting. In 62% of these lines, the same sentence also appears in the training data, in another picture.

Whole pages are harder than single lines, because the lines have to be found first. On 32 pages from Arabic books, 77% of the words were read correctly. Those pages were also used to improve the page-finding rules, so new pages may do worse.

Charts work best when they are clean and simple. On 80 bar charts from scientific papers, 74% were recognised as charts and just under half were read well.

## Limits

- Check important text and numbers against the original, above all in handwriting.
- Chart values measured from a picture are close, not exact.
- Sideways, upside-down and strongly curved pages are not supported.
- Scatter plots, maps, flow charts, formulas and bars with stripes or dots are not turned into values. Some charts with their numbers on the right side are missed too.
- Arabic vowel marks (tashkeel) are left out of the text.

## Data and credits

The datasets are not part of this repository. The code downloads them from their owners.

| Data | Used for |
|---|---|
| [IAM Handwriting Database](https://huggingface.co/datasets/Teklia/IAM-line) | English handwriting |
| [KHATT](https://huggingface.co/datasets/Teklia/KHATT_v1.0) | Arabic handwriting |
| [Muharaf](https://huggingface.co/datasets/aamijar/muharaf-public) | Arabic letters and manuscripts |
| [Arabic handwritten pages](https://huggingface.co/datasets/sedra-hugface/arabic-handwritten-ocr-eval) | Arabic handwriting |
| [Arabic letters and numbers](https://www.kaggle.com/datasets/mahmoudreda55/arabic-letters-numbers-ocr) | Printed Arabic letters and digits |
| [Arabic Document Atlas](https://huggingface.co/datasets/Bayanat-Labs/arabic-document-atlas) by Bayanat Labs, annotations under CC BY 4.0, scans from [Arabic Collections Online](https://aco.dlib.nyu.edu/) | Old printed Arabic books |
| [Google Fonts](https://github.com/google/fonts) and [FrequencyWords](https://github.com/hermitdave/FrequencyWords) | Drawing printed lines for training |

**IAM, KHATT and Muharaf are for research and other non-commercial use.** The included model learned from them.

## Licence

**This project is for testing only.** You may download it and run it to see how it works. You may not use it in or for a company, use it for real work, sell it, share copies of it, or put it in another product. The full terms are in [LICENSE](LICENSE). For anything else, ask for permission first.

The datasets and other people's material keep their own terms.
