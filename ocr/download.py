"""Every dataset this project learns from (Arabic and English only), and the code that downloads it.

Files that are already here are skipped, so this is safe to run again.
These are for training from scratch. To add new data to the finished model, use add_data.py.
"""
import os
import urllib.parse
import urllib.request

from huggingface_hub import snapshot_download

from .config import DATASETS

# folder name: (dataset on huggingface.co, exact version)
HUGGING_FACE = {
    # English handwriting, single lines
    "english_handwriting_iam": ("Teklia/IAM-line", "fbdad97500ce54635c0d1ba306bf535cb40656cf"),
    # Arabic handwriting, single lines, about 1,000 writers
    "arabic_handwriting_khatt": ("Teklia/KHATT_v1.0", "7da941f6705364c085107c75af4f75e5d421fa4e"),
    # Arabic letters and manuscripts, single lines
    "arabic_handwriting_muharaf": ("aamijar/muharaf-public", "20f5f2864fd922d30a9620c45fe2bb3049c702ef"),
    # Arabic handwriting, full pages
    "arabic_handwriting_pages": ("sedra-hugface/arabic-handwritten-ocr-eval", "9b5b8891e50031c326adeab71e092ee65d95f8fe"),
}

# Printed Arabic letters and digits. kagglehub.dataset_download() is not used here, because it unzips
# the files, and on Windows that puts the pictures of ٤ and ٥ in the same folder. The zip is read directly.
KAGGLE = "mahmoudreda55/arabic-letters-numbers-ocr"

# The 50,000 most used words of each language
WORDS = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/{0}/{0}_50k.txt"

# Free fonts from github.com/google/fonts, used to draw printed text
FONTS = {"arabic": """
    ofl/alexandria/Alexandria[wght].ttf ofl/almarai/Almarai-Bold.ttf ofl/almarai/Almarai-Light.ttf
    ofl/almarai/Almarai-Regular.ttf ofl/amiri/Amiri-Bold.ttf ofl/amiri/Amiri-Regular.ttf
    ofl/arefruqaa/ArefRuqaa-Bold.ttf ofl/arefruqaa/ArefRuqaa-Regular.ttf ofl/cairo/Cairo[slnt,wght].ttf
    ofl/changa/Changa[wght].ttf ofl/elmessiri/ElMessiri[wght].ttf ofl/harmattan/Harmattan-Bold.ttf
    ofl/harmattan/Harmattan-Regular.ttf ofl/ibmplexsansarabic/IBMPlexSansArabic-Bold.ttf
    ofl/ibmplexsansarabic/IBMPlexSansArabic-Light.ttf ofl/ibmplexsansarabic/IBMPlexSansArabic-Regular.ttf
    ofl/katibeh/Katibeh-Regular.ttf ofl/lalezar/Lalezar-Regular.ttf ofl/lateef/Lateef-Bold.ttf
    ofl/lateef/Lateef-Light.ttf ofl/lateef/Lateef-Regular.ttf ofl/lemonada/Lemonada[wght].ttf
    ofl/mada/Mada[wght].ttf ofl/marhey/Marhey[wght].ttf ofl/markazitext/MarkaziText[wght].ttf
    ofl/mirza/Mirza-Bold.ttf ofl/mirza/Mirza-Regular.ttf ofl/notokufiarabic/NotoKufiArabic[wght].ttf
    ofl/notonaskharabic/NotoNaskhArabic[wght].ttf ofl/notosansarabic/NotoSansArabic[wdth,wght].ttf
    ofl/playpensansarabic/PlaypenSansArabic[wght].ttf ofl/rakkas/Rakkas-Regular.ttf
    ofl/readexpro/ReadexPro[HEXP,wght].ttf ofl/reemkufi/ReemKufi[wght].ttf
    ofl/scheherazadenew/ScheherazadeNew-Bold.ttf ofl/scheherazadenew/ScheherazadeNew-Regular.ttf
    ofl/tajawal/Tajawal-Bold.ttf ofl/tajawal/Tajawal-Light.ttf ofl/tajawal/Tajawal-Regular.ttf
""", "latin": """
    apache/homemadeapple/HomemadeApple-Regular.ttf ofl/architectsdaughter/ArchitectsDaughter-Regular.ttf
    ofl/caveat/Caveat[wght].ttf ofl/courierprime/CourierPrime-Bold.ttf ofl/courierprime/CourierPrime-Regular.ttf
    ofl/dancingscript/DancingScript[wght].ttf ofl/ebgaramond/EBGaramond[wght].ttf
    ofl/indieflower/IndieFlower-Regular.ttf ofl/kalam/Kalam-Bold.ttf ofl/kalam/Kalam-Light.ttf
    ofl/kalam/Kalam-Regular.ttf ofl/lora/Lora[wght].ttf ofl/merriweather/Merriweather[opsz,wdth,wght].ttf
    ofl/montserrat/Montserrat[wght].ttf ofl/nothingyoucoulddo/NothingYouCouldDo.ttf
    ofl/opensans/OpenSans[wdth,wght].ttf ofl/oswald/Oswald[wght].ttf ofl/patrickhand/PatrickHand-Regular.ttf
    ofl/reeniebeanie/ReenieBeanie.ttf ofl/roboto/Roboto[wdth,wght].ttf ofl/shadowsintolight/ShadowsIntoLight.ttf
"""}


# More Arabic documents, added on 27 Dec 2026. They are taught with "Teach the model", see books() in data.py.
# 842 photos of official documents, without texts: good for trying the reader
KAGGLE_DOCUMENTS = "azharhasannsaif/arabic-official-documents"
# 127 pages of a printed Arabic textbook, without texts
PDF_DOCUMENTS = ("HumynLabs/Arabic_Documents_Dataset_PDF", "078cf8814aaed65ea3ec7a0ab69cebc694440b10")
# Pages of old printed Arabic books, with the text of every line. All of it is 172 GB in 1,809 parts,
# so only some parts are downloaded, spread out to get many different books (about 0.1 GB each).
ATLAS = ("Bayanat-Labs/arabic-document-atlas", "cf3f850f5f126a61f198c0dc345e0e67502528c0")
ATLAS_PARTS = 40


def _fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, part)
            break
        except OSError as e:
            if attempt == 2:
                raise RuntimeError(f"Could not download {path.name}: {e}") from None
    os.replace(part, path)


def download_documents(progress=lambda name, f: None):
    """Download the extra documents that are missing. Returns the folder with the book pages."""
    _step = lambda name, f: (print("Downloading", name, flush=True), progress(f"Downloading {name}", f))
    if not (DATASETS / "arabic_official_documents" / "dataset.zip").exists():
        _step("Arabic official documents", 0)
        _fetch(f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DOCUMENTS}", DATASETS / "arabic_official_documents" / "dataset.zip")
    if not any((DATASETS / "arabic_documents_pdf").glob("*.pdf")):
        _step("Arabic documents (PDF)", 0.1)
        snapshot_download(PDF_DOCUMENTS[0], repo_type="dataset", revision=PDF_DOCUMENTS[1], allow_patterns="*.pdf",
                          local_dir=DATASETS / "arabic_documents_pdf")
    folder = DATASETS / "arabic_document_atlas"
    parts = [f"data/pages/shard-{round(i * 1808 / (ATLAS_PARTS - 1)):06}.parquet" for i in range(ATLAS_PARTS)]
    if not all((folder / p).exists() for p in parts):
        _step(f"Arabic book pages ({ATLAS_PARTS} parts)", 0.2)
        snapshot_download(ATLAS[0], repo_type="dataset", revision=ATLAS[1], local_dir=folder,
                          allow_patterns=[*parts, "data/reference_pairs/*.parquet", "DATA_LICENSE.md", "ATTRIBUTION.md"])
    return folder / "data" / "pages"


def download_all(progress=lambda name, f: None):
    """Download everything that is missing. Returns the datasets folder."""
    for n, (folder, (name, version)) in enumerate(HUGGING_FACE.items()):
        if not any((DATASETS / folder).glob("train*.parquet")) or not any((DATASETS / folder).glob("test*.parquet")):
            progress(f"Downloading {name}", n / 6)
            path = snapshot_download(name, repo_type="dataset", revision=version, allow_patterns="*.parquet",
                                     local_dir=DATASETS / folder / "download")
            for f in (DATASETS / folder / "download").rglob("*.parquet"):
                os.replace(f, DATASETS / folder / f.name)
            print("Path to dataset files:", path, flush=True)
    progress("Downloading the Kaggle letters and digits", 4 / 6)
    _fetch(f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE}", DATASETS / "kaggle_letters_digits" / "dataset.zip")
    progress("Downloading word lists and fonts", 5 / 6)
    for language in ("ar", "en"):
        _fetch(WORDS.format(language), DATASETS / "word_lists" / f"{language}_50k.txt")
    for kind, files in FONTS.items():
        for f in files.split():
            _fetch("https://raw.githubusercontent.com/google/fonts/main/" + urllib.parse.quote(f), DATASETS / "fonts" / kind / f.split("/")[-1])
    return DATASETS
