"""Add new data for the model to learn. Used by add_data.py and by the website.

  python -m ocr.add LINK_OR_FOLDER_OR_ZIP ...           prepare it
  python -m ocr.add LINK_OR_FOLDER_OR_ZIP ... --train   prepare it, then teach it to the current model
"""
import argparse
import sys
import time
from pathlib import Path

from . import mydata, sources, train
from .config import MODEL_FILE

SUSPICIOUS = 0.75  # if the model misreads this much of it, the labels are probably not what the pictures say

DIFFERENT = 0.3    # see drop_unreliable


def misread(slug):
    """How much of a dataset the current model reads wrong, from a sample."""
    if not MODEL_FILE.exists():
        return None
    model, chars, _ = train.load_model(MODEL_FILE, train.DEVICE)
    if model.shape["height"] != train.HEIGHT:
        return None
    return train.evaluate(model, chars, mydata.dataset_lines(slug)[0], 300)["error"]


def drop_unreliable(about):
    """For text made by another OCR program: keep only lines where our model reads roughly the same."""
    model, chars, _ = train.load_model(MODEL_FILE, train.DEVICE)
    lines = mydata.dataset_lines(about["slug"])[0]
    wrong = train.misreads(model, chars, lines)
    good = [i for i, d in enumerate(wrong) if d <= DIFFERENT * len(lines.texts[i])]
    return mydata.keep_only(about["slug"], good, "had text that did not seem to match")


def add(source, title=None):
    """Returns (summary, message)"""
    shown = {"stage": "", "at": 0.0}

    def progress(stage, f):
        kind = stage.split(",")[0]
        if kind == shown["stage"] and time.time() - shown["at"] < (0.5 if f < 1 else 0):
            return
        train.report(stage, f)
        if kind != shown["stage"]:
            print("  " + kind, flush=True)
        shown.update(stage=kind, at=time.time())
    about = mydata.add_dataset(source, progress, title)
    if about["machine"] and MODEL_FILE.exists():
        progress("Checking the texts", 1)
        about = drop_unreliable(about)
    message = f"Added {about['count']:,} pictures from {about['title']}."
    if about["skipped"]:
        message += " Left out: " + ", ".join(f"{n:,} that {why}" for why, n in about["skipped"].items()) + "."
    if about["limited"]:
        message += f" Only about {sources.MAX_LINES:,} are used, to keep training quick."
    progress("Trying the current model on it", 1)
    about["misread"] = misread(about["slug"])
    about["suspicious"] = about["misread"] is not None and about["misread"] > SUSPICIOUS
    if about["misread"] is not None:
        message += f" The current model reads {min(1, about['misread']):.0%} of its characters wrong."
    return about, message


def agreed(question):
    try:
        return input(question).strip().lower().startswith("y")
    except EOFError:  # nobody is there to answer
        print()
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+")
    p.add_argument("--train", action="store_true", help="teach the model afterwards")
    p.add_argument("--title", help="name to show for it")
    p.add_argument("--temporary", action="store_true", help="delete the given zip afterwards")
    args = p.parse_args()
    args.lock = train.only_one()  # held until this program ends
    try:
        here = {(d["kind"], d["from"]) for d in mydata.datasets()}
        message = ""
        for s in args.sources:
            kind, where = sources.recognise(s)
            if args.train and kind in ("kaggle", "hugging face") and (kind, where) in here:
                print(f"{where} was added before.", flush=True)
                continue
            print(f"Adding {where}", flush=True)
            about, message = add(s, args.title)
            print("  " + message, flush=True)
            for n in range(min(5, about["count"])):
                print("    example:", mydata.example(about["slug"], n)[1], flush=True)
            if about["suspicious"]:
                message += " That is a lot. Check that the texts below really say what is in the pictures before you train."
                if args.train:
                    print("\n  The model reads almost all of it wrong. Usually that means the labels are not the text in the\n"
                          "  pictures (for example 'alef' or '01' instead of ا). Look at the examples above.")
                    if not agreed("  Teach it anyway? (y/n) "):
                        mydata.remove_dataset(about["slug"])
                        print(f"  {about['title']} was taken out again.", flush=True)
        if args.train:
            train.update(argparse.Namespace(size=1.0, passes=1, lr=3e-4))
        else:
            train.report("Finished", 1, "done", message=message)
    except KeyboardInterrupt:
        train.report("Stopped", 0, "failed", message="Stopped.")
        print("\nStopped.")
    except (ValueError, RuntimeError) as e:  # explained in plain words already
        train.report("Stopped", 0, "failed", message=str(e))
        sys.exit(f"\n{e}")
    except Exception as e:
        train.report("Stopped", 0, "failed", message=f"Something went wrong: {type(e).__name__}. {e}")
        raise
    finally:
        if args.temporary:
            Path(args.sources[0]).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
