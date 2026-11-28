"""
Identity-document reader: passport / ID card.

1. Face   : YuNet finds the portrait photo on the document -> SFace embedding
            (this face is then searched for in the video)
2. OCR    : RapidOCR (PP-OCR text detector + recognizer, ONNX runtime)
3. MRZ    : the Machine Readable Zone (ICAO 9303) at the bottom of the document is
            located, OCR errors are fixed per field type, and every field is
            validated with its check digit.
            Supported formats:  TD3 (passport, 2x44), TD2 (2x36), TD1 (ID card, 3x30)
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional

import cv2
import numpy as np

_ocr_engine = None


def get_ocr():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr import RapidOCR
        _ocr_engine = RapidOCR()
    return _ocr_engine


# --------------------------------------------------------------------------- #
@dataclass
class DocumentInfo:
    doc_format: str = "unknown"                 # TD1 / TD2 / TD3 / no MRZ
    fields: Dict[str, str] = field(default_factory=dict)
    checks: Dict[str, bool] = field(default_factory=dict)   # check-digit results
    sources: Dict[str, str] = field(default_factory=dict)   # where each field came from
    mrz_lines: List[str] = field(default_factory=list)
    ocr_lines: List[tuple] = field(default_factory=list)    # (text, score)
    face_feat: Optional[np.ndarray] = None
    face_crop: Optional[np.ndarray] = None
    annotated: Optional[np.ndarray] = None

    @property
    def mrz_valid(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    @property
    def full_name(self) -> str:
        g, s = self.fields.get("Given names", ""), self.fields.get("Surname", "")
        return f"{g} {s}".strip()


# --------------------------------------------------------------------------- #
# MRZ helpers
# --------------------------------------------------------------------------- #
_TO_DIGIT = str.maketrans({"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1",
                           "T": "1", "Z": "2", "S": "5", "G": "6", "B": "8"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"})
_AMBIG = {"0": "OD", "O": "0Q", "1": "I", "I": "1", "5": "S", "S": "5", "8": "B",
          "B": "8", "2": "Z", "Z": "2", "6": "G", "G": "6"}


def check_digit(s: str) -> str:
    w = (7, 3, 1)
    total = 0
    for i, c in enumerate(s):
        if c.isdigit():
            v = int(c)
        elif c.isalpha():
            v = ord(c) - 55          # A=10 ... Z=35
        else:
            v = 0                    # '<'
        total += v * w[i % 3]
    return str(total % 10)


def _num(s):
    return s.translate(_TO_DIGIT)


def _alpha(s):
    return s.translate(_TO_ALPHA)


def _repair_alnum(s: str, chk: str) -> str:
    """Alphanumeric field (document number): try swapping ambiguous OCR
    characters until the check digit matches."""
    if check_digit(s) == chk:
        return s
    pos = [i for i, c in enumerate(s) if c in _AMBIG][:6]
    for combo in product(*[[s[i]] + list(_AMBIG[s[i]]) for i in pos]):
        t = list(s)
        for i, c in zip(pos, combo):
            t[i] = c
        t = "".join(t)
        if check_digit(t) == chk:
            return t
    return s


def _date(yymmdd: str, future: bool) -> str:
    if not yymmdd.isdigit():
        return yymmdd
    yy, mm, dd = int(yymmdd[:2]), yymmdd[2:4], yymmdd[4:]
    now = _dt.date.today().year % 100
    century = 2000 if (future or yy <= now) else 1900
    return f"{dd}/{mm}/{century + yy}"


def _clean(t: str) -> str:
    t = t.upper().replace(" ", "").replace("«", "<").replace("‹", "<")
    return re.sub(r"[^A-Z0-9<]", "", t)


def _fit(line: str, n: int) -> str:
    """Pad/trim an OCR'd MRZ line to n chars. Missing chars are almost always
    filler '<' just before the final check digit, so we fix the middle."""
    if len(line) == n:
        return line
    if len(line) < n:
        return line[:-1] + "<" * (n - len(line)) + line[-1]
    return line[:n]


def _names(s: str):
    s = _alpha(s)
    parts = s.split("<<", 1)
    sur = parts[0].replace("<", " ").strip()
    giv = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
    return sur, re.sub(r"\s+", " ", giv)


def _parse_td3_td2(l1: str, l2: str, n: int, info: DocumentInfo):
    l1, l2 = _fit(l1, n), _fit(l2, n)
    doc_type = l1[0:2].replace("<", "")
    country = _alpha(l1[2:5])
    sur, giv = _names(l1[5:])
    docnum = _repair_alnum(l2[0:9], _num(l2[9]))
    nat = _alpha(l2[10:13])
    dob, dob_c = _num(l2[13:19]), _num(l2[19])
    sex = {"0": "O"}.get(l2[20], l2[20]).replace("<", "X")
    exp, exp_c = _num(l2[21:27]), _num(l2[27])
    l2 = docnum + _num(l2[9]) + nat + dob + dob_c + sex.replace("X", "<") + exp + exp_c + l2[28:]

    info.fields.update({
        "Document type": doc_type, "Issuing country": country,
        "Surname": sur, "Given names": giv, "Document number": docnum.replace("<", ""),
        "Nationality": nat, "Date of birth": _date(dob, False), "Sex": sex,
        "Date of expiry": _date(exp, True),
    })
    info.checks.update({
        "Document number": check_digit(docnum) == _num(l2[9]),
        "Date of birth": check_digit(dob) == dob_c,
        "Date of expiry": check_digit(exp) == exp_c,
    })
    if n == 44:   # TD3: personal number + composite
        pn = l2[28:42]
        if pn.strip("<"):
            info.fields["Personal number"] = pn.replace("<", "")
        comp = l2[0:10] + l2[13:20] + l2[21:43]
        info.checks["Composite"] = check_digit(comp) == _num(l2[43])
    info.mrz_lines = [l1, l2]


def _parse_td1(l1: str, l2: str, l3: str, info: DocumentInfo):
    l1, l2, l3 = _fit(l1, 30), _fit(l2, 30), _fit(l3, 30)
    docnum = _repair_alnum(l1[5:14], _num(l1[14]))
    dob, dob_c = _num(l2[0:6]), _num(l2[6])
    exp, exp_c = _num(l2[8:14]), _num(l2[14])
    sur, giv = _names(l3)
    info.fields.update({
        "Document type": l1[0:2].replace("<", ""), "Issuing country": _alpha(l1[2:5]),
        "Surname": sur, "Given names": giv, "Document number": docnum.replace("<", ""),
        "Nationality": _alpha(l2[15:18]), "Date of birth": _date(dob, False),
        "Sex": l2[7].replace("<", "X"), "Date of expiry": _date(exp, True),
    })
    info.checks.update({
        "Document number": check_digit(docnum) == _num(l1[14]),
        "Date of birth": check_digit(dob) == dob_c,
        "Date of expiry": check_digit(exp) == exp_c,
    })
    info.mrz_lines = [l1, l2, l3]


def _rows(txts, boxes):
    """Merge OCR boxes on the same text row (MRZ lines are sometimes split)."""
    items = []
    for t, b in zip(txts, boxes):
        b = np.asarray(b)
        items.append((b[:, 1].mean(), b[:, 0].min(), b[:, 1].max() - b[:, 1].min(), t))
    items.sort()
    rows = []
    for yc, x, h, t in items:
        if rows and abs(yc - rows[-1][0]) < 0.5 * h:
            rows[-1][1].append((x, t))
        else:
            rows.append([yc, [(x, t)]])
    return ["".join(t for _, t in sorted(r[1])) for r in rows]


def parse_mrz(txts, boxes, info: DocumentInfo) -> bool:
    lines = [_clean(r) for r in _rows(txts, boxes)]
    cand = [l for l in lines if len(l) >= 25 and ("<<" in l or l.count("<") >= 3)]
    # take the last MRZ-looking block (MRZ is at the bottom)
    for n_lines in (2, 3):
        if len(cand) >= n_lines:
            blk = cand[-n_lines:]
            L = int(np.median([len(l) for l in blk]))
            if n_lines == 2 and L >= 40:
                info.doc_format = "TD3 (passport)"
                _parse_td3_td2(blk[0], blk[1], 44, info)
                return True
            if n_lines == 2 and 33 <= L < 40:
                info.doc_format = "TD2"
                _parse_td3_td2(blk[0], blk[1], 36, info)
                return True
            if n_lines == 3 and 27 <= L < 33:
                info.doc_format = "TD1 (ID card)"
                _parse_td1(*blk, info)
                return True
    # partial MRZ: only the name line is readable (e.g. line 2 hidden/damaged)
    for l in reversed(cand):
        if re.match(r"^[PIAC][A-Z0-9<][A-Z0-9]{3}", l) and "<<" in l[5:]:
            sur, giv = _names(l[5:])
            info.fields.update({"Document type": l[0:2].replace("<", ""),
                                "Issuing country": _alpha(l[2:5]),
                                "Surname": sur, "Given names": giv})
            info.mrz_lines = [l]
            info.doc_format = ("TD3 (passport)" if len(l) >= 40 else "MRZ") + \
                              " - partial MRZ (name line only)"
            return True
    return False


# --------------------------------------------------------------------------- #
# Printed fields (Visual Inspection Zone): find a label, read the text below it
# --------------------------------------------------------------------------- #
_VIZ_LABELS = {
    "Surname": ["surname", "sumame", "surnane", "last name"],
    "Given names": ["given names", "given name", "first name"],
    "Nationality": ["nationality"],
    "Date of birth": ["date of birth"],
    "Place of birth": ["place of birth"],
    "Sex": ["sex"],
    "Date of issue": ["date of issue"],
    "Date of expiry": ["date of expiry", "expiry date"],
    "Document number": ["passport no.", "passport no", "document no", "card no"],
    "Authority": ["authority"],
}


def _label_of(text: str):
    from difflib import SequenceMatcher
    t = text.lower().strip()
    best, best_r = None, 0.0
    for part in {t, t.split("/")[-1].strip()}:
        for key, aliases in _VIZ_LABELS.items():
            for a in aliases:
                r = SequenceMatcher(None, part, a).ratio()
                if len(a) > 4 and part.endswith(a):
                    r = max(r, 0.95)
                if r > best_r:
                    best, best_r = key, r
    return best if best_r >= 0.8 else None


def _viz_date(t: str) -> str:
    s = _num(t.upper())
    tok = re.findall(r"\d+", s)
    if len(tok) == 3:
        d, m, y = tok
        if len(y) == 5 and y[0] == "1":       # '/' read as '1'
            y = y[1:]
        if len(d) <= 2 and len(m) <= 2 and len(y) == 4:
            return f"{int(d):02d}/{int(m):02d}/{y}"
    if len(tok) == 1:
        x = tok[0]
        if len(x) == 8:
            return f"{x[:2]}/{x[2:4]}/{x[4:]}"
        if len(x) == 10 and x[2] == x[5] == "1":
            return f"{x[:2]}/{x[3:5]}/{x[6:]}"
        if len(x) == 5 and x[2] == "1":       # year hidden
            return f"{x[:2]}/{x[3:]}/????"
    return t.strip()


def parse_viz(txts, scores, boxes) -> Dict[str, str]:
    items = []
    for t, s, b in zip(txts, scores, boxes):
        b = np.asarray(b)
        items.append(dict(t=t, s=float(s), x=b[:, 0].min(), y0=b[:, 1].min(),
                          y1=b[:, 1].max(), lab=_label_of(t)))
    out = {}
    for lab in items:
        key = lab["lab"]
        if key is None or key in out:
            continue
        h = lab["y1"] - lab["y0"]
        # value: just below the label, starting near the label's left edge
        # (allowed a bit further to the right, never far to the left)
        below = [v for v in items if v["lab"] is None
                 and 0 <= v["y0"] - lab["y1"] + 0.3 * h <= 1.8 * h
                 and -max(60, 2.5 * h) <= v["x"] - lab["x"] <= 8 * h]
        if not below:
            continue
        # prefer confident OCR, then the closest line, then the closest x
        v = min(below, key=lambda v: (v["s"] < 0.75, v["y0"], abs(v["x"] - lab["x"])))
        val = v["t"].strip()
        if key.startswith("Date"):
            val = _viz_date(val)
        out[key] = val
    return out


# --------------------------------------------------------------------------- #
def read_document(img: np.ndarray, searcher) -> DocumentInfo:
    """Full pipeline on a document image (BGR)."""
    info = DocumentInfo()

    # --- face on the document
    try:
        feat, face, vis = searcher.reference_from_image(img)
        info.face_feat, info.annotated = feat, vis
        x, y, w, h = face[:4].astype(int)
        H, W = vis.shape[:2]
        p = int(0.3 * h)
        info.face_crop = vis[max(0, y - p):min(H, y + h + p),
                             max(0, x - p):min(W, x + w + p)].copy()
    except ValueError:
        pass

    # --- OCR
    res = get_ocr()(img)
    txts = list(res.txts) if res.txts is not None else []
    scores = list(res.scores) if res.scores is not None else []
    boxes = list(res.boxes) if res.boxes is not None else []
    info.ocr_lines = [(t, float(s)) for t, s in zip(txts, scores)]

    # --- MRZ (most reliable: fixed format + check digits)
    if not (txts and parse_mrz(txts, boxes, info)):
        info.doc_format = "no MRZ found"
    for k in info.fields:
        info.sources[k] = "MRZ ✔" if info.checks.get(k) else "MRZ"

    # --- printed fields fill whatever the MRZ did not give
    if txts:
        for k, v in parse_viz(txts, scores, boxes).items():
            if v and not info.fields.get(k):
                info.fields[k] = v
                info.sources[k] = "printed text"
    return info


if __name__ == "__main__":
    import sys
    from face_search import FaceSearcher
    d = read_document(cv2.imread(sys.argv[1]), FaceSearcher())
    print("Format:", d.doc_format, "| face found:", d.face_feat is not None)
    for k, v in d.fields.items():
        print(f"  {k:16s}: {v:30s} [{d.sources.get(k, '')}]")
    if d.checks:
        print("Check digits:", d.checks, "-> valid" if d.mrz_valid else "-> INVALID")
    else:
        print("Check digits: not available (MRZ line 2 not readable)")
