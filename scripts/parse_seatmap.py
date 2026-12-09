"""Parse the public Concertgebouworkest seat map (hall SVG + taken-seats JSON) into data/tickets/seats_<event>.json.

Each seat: section id, row, seat number, price zone, price (EUR), available (not in the taken list), SVG x/y (seat centre).
"""
import json
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

EV = sys.argv[1] if len(sys.argv) > 1 else "111543"
D = "data/tickets"
PRICES = {2: 174.90, 3: 130.90, 4: 97.90, 5: 59.00, 6: 29.00}     # legend on the ticket page, 28 Jan 2027


def mat(t):
    if not t:
        return np.eye(3)
    m = re.match(r"matrix\(([^)]*)\)", t.strip())
    a, b, c, d, e, f = map(float, re.split(r"[ ,]+", m.group(1).strip()))
    return np.array([[a, c, e], [b, d, f], [0, 0, 1]])


def main():
    raw = open(f"{D}/hallsvg_{EV}.html").read()
    root = ET.fromstring(raw)
    taken = set(json.load(open(f"{D}/takenseats_{EV}.json"))["si"])
    seats, texts = [], []

    def walk(el, M, section):
        M = M @ mat(el.get("transform"))
        tag = el.tag.split("}")[-1]
        cls = el.get("class") or ""
        if tag == "g" and "section" in cls.split():
            section = el.get("id")
        if tag == "g" and "seat" in cls.split():
            c = [x for x in el if x.tag.endswith("circle")][0]
            p = M @ np.array([float(c.get("cx")), float(c.get("cy")), 1.0])
            sid = int(el.get("id").split("-")[1])
            z = int(el.get("data-price-zone-id"))
            seats.append({"id": sid, "section": section, "row": el.get("data-row-name"), "seat": el.get("data-seat-name"),
                          "zone": z, "price": PRICES.get(z), "available": sid not in taken,
                          "x": round(float(p[0]), 1), "y": round(float(p[1]), 1)})
            return
        if tag == "text":
            t = "".join(el.itertext()).strip()
            if t and not t.isdigit():
                xs_ = [el.get("x")] + [s.get("x") for s in el]
                ys_ = [el.get("y")] + [s.get("y") for s in el]
                x = float(next((v for v in xs_ if v), 0))
                y = float(next((v for v in ys_ if v), 0))
                p = M @ np.array([x, y, 1.0])
                texts.append({"t": t, "x": round(float(p[0]), 1), "y": round(float(p[1]), 1)})
        for ch in el:
            walk(ch, M, section)

    walk(root, np.eye(3), None)
    out = {"event": EV, "prices": PRICES, "seats": seats, "labels": texts}
    json.dump(out, open(f"{D}/seats_{EV}.json", "w"))
    xs, ys = np.array([s["x"] for s in seats]), np.array([s["y"] for s in seats])
    print(len(seats), "seats,", sum(s["available"] for s in seats), "available; x", xs.min(), xs.max(), "y", ys.min(), ys.max())
    for sec in sorted({s["section"] for s in seats}):
        ss = [s for s in seats if s["section"] == sec]
        zx = np.array([s["x"] for s in ss]); zy = np.array([s["y"] for s in ss])
        zones = {z: sum(1 for s in ss if s["zone"] == z) for z in sorted({s["zone"] for s in ss})}
        print(sec, len(ss), "avail", sum(s["available"] for s in ss), "x %.0f-%.0f y %.0f-%.0f" % (zx.min(), zx.max(), zy.min(), zy.max()),
              "rows", sorted({s["row"] for s in ss}, key=lambda r: (len(r), r))[:3], "...", zones)
    print(texts)


if __name__ == "__main__":
    main()
