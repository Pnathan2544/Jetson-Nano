# -*- coding: utf-8 -*-
"""
Interactive annotation tool for drawing lines and ROI on an image.
Output is saved to annotations.json for use in RTSP stream processing.

Usage:
    python annotate.py <image.jpg> [--output annotations.json]

Controls:
    i       - Add IN line  (click 2 points)
    o       - Add OUT line (click 2 points)
    r       - Draw ROI polygon (click points, Enter to close)
    d       - Delete last point / last annotation
    c       - Clear ALL annotations
    s       - Save to JSON
    q       - Quit
"""

import cv2
import json
import sys
import argparse
import numpy as np

COLORS = {
    "in":  (0, 220, 0),    # green
    "out": (0, 60, 255),   # red
    "roi": (0, 200, 255),  # yellow
}

state = {
    "image":        None,
    "display":      None,
    "mode":         None,       # "line_in" | "line_out" | "roi"
    "lines":        [],         # [{"label": "in"|"out", "points": [[x1,y1],[x2,y2]]}]
    "roi":          None,       # [[x,y], ...] polygon points
    "pending_pts":  [],         # points collected for current line or roi polygon
    "mouse_pos":    (0, 0),
    "output_path":  "annotations.json",
}


# ── drawing ──────────────────────────────────────────────────────────────────

def redraw():
    img = state["image"].copy()
    color_roi = COLORS["roi"]

    # Committed ROI polygon
    if state["roi"] and len(state["roi"]) >= 2:
        pts = np.array(state["roi"], dtype=np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=color_roi, thickness=2)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color_roi)
        cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
        for pt in state["roi"]:
            cv2.circle(img, tuple(pt), 5, color_roi, -1)
        cx = sum(p[0] for p in state["roi"]) // len(state["roi"])
        cy = sum(p[1] for p in state["roi"]) // len(state["roi"])
        cv2.putText(img, "ROI", (cx - 15, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_roi, 2)

    # Committed lines
    for idx, line in enumerate(state["lines"]):
        pts   = line["points"]
        label = line["label"]
        color = COLORS[label]
        p1, p2 = tuple(pts[0]), tuple(pts[1])
        cv2.line(img, p1, p2, color, 2)
        cv2.circle(img, p1, 5, color, -1)
        cv2.circle(img, p2, 5, color, -1)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(img, f"L{idx + 1}({label})", (mid[0] + 4, mid[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Pending points (line or roi polygon in progress)
    pending = state["pending_pts"]
    if pending:
        if state["mode"] == "roi":
            color = color_roi
            # draw edges so far
            for i in range(len(pending) - 1):
                cv2.line(img, tuple(pending[i]), tuple(pending[i + 1]), color, 1)
            # closing preview back to first point
            cv2.line(img, tuple(pending[-1]), state["mouse_pos"], color, 1)
            cv2.line(img, tuple(pending[0]),  state["mouse_pos"], color, 1, cv2.LINE_AA)
            for pt in pending:
                cv2.circle(img, tuple(pt), 5, color, -1)
        else:
            color = COLORS["in"] if state["mode"] == "line_in" else COLORS["out"]
            cv2.circle(img, tuple(pending[0]), 5, color, -1)
            cv2.line(img, tuple(pending[0]), state["mouse_pos"], color, 1)

    # HUD
    mode_label = {
        "line_in":  "Mode: IN line  — click 2 points",
        "line_out": "Mode: OUT line — click 2 points",
        "roi":      "Mode: ROI polygon — click points, Enter to close",
        None:       "Press  i / o / r  to start annotating",
    }[state["mode"]]
    cv2.putText(img, mode_label, (10, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    state["display"] = img
    cv2.imshow("Annotator", img)


# ── mouse ─────────────────────────────────────────────────────────────────────

def on_mouse(event, x, y, flags, _):
    state["mouse_pos"] = (x, y)

    if state["mode"] == "roi":
        if event == cv2.EVENT_MOUSEMOVE:
            redraw()
        elif event == cv2.EVENT_LBUTTONDOWN:
            state["pending_pts"].append([x, y])
            redraw()

    elif state["mode"] in ("line_in", "line_out"):
        if event == cv2.EVENT_MOUSEMOVE:
            redraw()
        elif event == cv2.EVENT_LBUTTONDOWN:
            state["pending_pts"].append([x, y])
            if len(state["pending_pts"]) == 2:
                label = "in" if state["mode"] == "line_in" else "out"
                state["lines"].append({
                    "label":  label,
                    "points": state["pending_pts"].copy(),
                })
                state["pending_pts"].clear()
                redraw()
                print_status()
            else:
                redraw()


# ── helpers ───────────────────────────────────────────────────────────────────

def print_status():
    print("\n--- Annotations ---")
    for i, line in enumerate(state["lines"]):
        p = line["points"]
        print(f"  Line {i + 1} ({line['label']:3s}): ({p[0][0]},{p[0][1]}) -> ({p[1][0]},{p[1][1]})")
    if state["roi"]:
        pts_str = ", ".join(f"({p[0]},{p[1]})" for p in state["roi"])
        print(f"  ROI polygon ({len(state['roi'])} pts): {pts_str}")
    print()


def save():
    output = {
        "lines": [
            {
                "label": l["label"],
                "x1": l["points"][0][0], "y1": l["points"][0][1],
                "x2": l["points"][1][0], "y2": l["points"][1][1],
            }
            for l in state["lines"]
        ],
        "roi": (
            [{"x": p[0], "y": p[1]} for p in state["roi"]]
            if state["roi"] else None
        ),
    }
    path = state["output_path"]
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved → {path}")
    print(json.dumps(output, indent=2))


def print_help():
    print("\n┌─ Controls ──────────────────────────────────────┐")
    print("│  i      Add IN line   (click 2 points)          │")
    print("│  o      Add OUT line  (click 2 points)          │")
    print("│  r      Draw ROI polygon (click points)         │")
    print("│  Enter  Close & commit ROI polygon (≥3 pts)     │")
    print("│  d      Undo last point / delete last shape     │")
    print("│  c      Clear ALL annotations                   │")
    print("│  s      Save to JSON                            │")
    print("│  q      Quit                                    │")
    print("└─────────────────────────────────────────────────┘\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Annotate lines and ROI on an image.")
    parser.add_argument("image", help="Path to JPG/PNG image")
    parser.add_argument("--output", default="annotations.json",
                        help="Output JSON path (default: annotations.json)")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Error: cannot load '{args.image}'")
        sys.exit(1)

    state["image"]       = img
    state["output_path"] = args.output

    print(f"Loaded: {args.image}  ({img.shape[1]}x{img.shape[0]})")
    print_help()

    cv2.namedWindow("Annotator", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Annotator", on_mouse)
    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('i'):
            state["mode"] = "line_in"
            state["pending_pts"].clear()
            print("Mode: IN line — click first point")
            redraw()
        elif key == ord('o'):
            state["mode"] = "line_out"
            state["pending_pts"].clear()
            print("Mode: OUT line — click first point")
            redraw()
        elif key == ord('r'):
            state["mode"] = "roi"
            state["pending_pts"].clear()
            print("Mode: ROI polygon — click points, press Enter to close (need ≥3)")
            redraw()
        elif key in (13, 10):  # Enter — close ROI polygon
            if state["mode"] == "roi" and len(state["pending_pts"]) >= 3:
                state["roi"] = state["pending_pts"].copy()
                state["pending_pts"].clear()
                redraw()
                print_status()
            else:
                pts_so_far = len(state["pending_pts"])
                print(f"Need at least 3 points to close ROI (have {pts_so_far})")
        elif key == ord('d'):
            if state["pending_pts"]:
                state["pending_pts"].pop()
                print(f"Removed last point ({len(state['pending_pts'])} remaining)")
            elif state["lines"]:
                removed = state["lines"].pop()
                print(f"Deleted: Line ({removed['label']})")
            elif state["roi"]:
                state["roi"] = None
                print("Deleted: ROI")
            redraw()
        elif key == ord('c'):
            state["lines"].clear()
            state["roi"] = None
            state["pending_pts"].clear()
            print("Cleared all annotations")
            redraw()
        elif key == ord('s'):
            save()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
