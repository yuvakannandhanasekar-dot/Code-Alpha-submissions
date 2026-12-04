"""Recognise handwriting in an image from the command line.

    python predict.py image.png                 # auto: CRNN text recognition
    python predict.py letter.png --mode char    # single character, top-5
    python predict.py digit.png --mode char --digits
    python predict.py word.png --mode segment   # segment + CNN per character
    python predict.py page.jpg --mode all --debug boxes.png
"""

import argparse

from hwr.recognizer import HandwritingRecognizer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--mode", choices=["text", "char", "segment", "all"], default="text")
    ap.add_argument("--digits", action="store_true", help="use the MNIST digit model")
    ap.add_argument("--char-model")
    ap.add_argument("--crnn-model")
    ap.add_argument("--no-dict", action="store_true", help="disable dictionary correction")
    ap.add_argument("--debug", help="save segmentation visualisation to this path")
    args = ap.parse_args()

    r = HandwritingRecognizer(char_model=args.char_model, crnn_model=args.crnn_model)
    for path in args.images:
        print(f"== {path}")
        if args.mode in ("char", "all"):
            top = r.recognize_char(path, digits_only=args.digits)
            print("  character (CNN): " + "  ".join(f"{c} {p * 100:.1f}%" for c, p in top))
        if args.mode in ("segment", "all"):
            print("  segmented (CNN): " + r.recognize_segmented(path, args.digits).replace("\n", "\n                   "))
        if args.mode in ("text", "all"):
            if r.crnn is None:
                print("  text (CRNN):      models/crnn.pt missing - run train_crnn.py "
                      "(falling back to segment + CNN)")
                print("  segmented (CNN): " + r.recognize_segmented(path, args.digits))
                continue
            text, lines = r.recognize_text(path, use_lexicon=not args.no_dict, return_details=True)
            for ln in lines:
                print(f"  text (CRNN):      {ln['text']}    [conf {ln['confidence']:.2f}]")
            if not lines:
                print("  text (CRNN):      <nothing found>")
        if args.debug:
            print("  debug image ->", r.debug_image(path, args.debug))


if __name__ == "__main__":
    main()
