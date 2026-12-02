"""Generate exact-size calibration/marker PDFs on US Letter paper.

Outputs (in ./targets):
  aruco_4x4_id0_150mm_LETTER.pdf      single ArUco marker, black square = 150 mm
  charuco_7x5_35mm_26mm_DICT5x5_LETTER.pdf   ChArUco board for calibration
  checkerboard_10x7_25mm_LETTER.pdf   plain checkerboard (9x6 inner corners)

Every page has a 100 mm check bar in BOTH directions (horizontal and vertical)
so you can confirm the printer did not scale either axis.
PRINT AT "ACTUAL SIZE" / 100 %, NOT "FIT TO PAGE".
"""
import os
import cv2
import numpy as np
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets")
os.makedirs(OUT, exist_ok=True)


def check_bars(c, x0, y0, horizontal=True):
    """100 mm bar with 10 mm ticks. (x0, y0) in mm from bottom-left."""
    c.setLineWidth(0.4)
    c.setStrokeColorRGB(0, 0, 0)
    if horizontal:
        c.line(x0 * mm, y0 * mm, (x0 + 100) * mm, y0 * mm)
        for k in range(11):
            h = 3 if k in (0, 5, 10) else 1.5
            c.line((x0 + 10 * k) * mm, y0 * mm, (x0 + 10 * k) * mm, (y0 + h) * mm)
        c.setFont("Helvetica", 7)
        c.drawString(x0 * mm, (y0 + 4) * mm, "Check: this bar = 100 mm")
    else:
        c.line(x0 * mm, y0 * mm, x0 * mm, (y0 + 100) * mm)
        for k in range(11):
            h = 3 if k in (0, 5, 10) else 1.5
            c.line(x0 * mm, (y0 + 10 * k) * mm, (x0 + h) * mm, (y0 + 10 * k) * mm)
        c.saveState()
        c.translate((x0 - 1.5) * mm, y0 * mm)
        c.rotate(90)
        c.setFont("Helvetica", 7)
        c.drawString(0, 0, "Check: this bar = 100 mm")
        c.restoreState()


def footer(c, text_lines, x0=12, y0=8):
    c.setFont("Helvetica", 7.5)
    for i, t in enumerate(text_lines):
        c.drawString(x0 * mm, (y0 + 3.5 * (len(text_lines) - 1 - i)) * mm, t)


def draw_bits(c, bits, x0, y0, size_mm):
    """Draw a binary bit matrix (0=black) as vector squares. (x0,y0)=bottom-left mm."""
    n = bits.shape[0]
    cell = size_mm / n
    c.setFillColorRGB(1, 1, 1)
    c.rect(x0 * mm, y0 * mm, size_mm * mm, size_mm * mm, stroke=0, fill=1)
    c.setFillColorRGB(0, 0, 0)
    # merge horizontal runs of black cells to avoid hairline seams between cells
    for r in range(n):
        ytop = y0 + size_mm - r * cell
        cstart = None
        for col in range(n + 1):
            black = col < n and bits[r, col] == 0
            if black and cstart is None:
                cstart = col
            if not black and cstart is not None:
                c.rect((x0 + cstart * cell) * mm, (ytop - cell) * mm,
                       (col - cstart) * cell * mm, cell * mm, stroke=0, fill=1)
                cstart = None


def aruco_page():
    W, H = letter  # portrait 215.9 x 279.4 mm
    side = 150.0
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    bits = cv2.aruco.generateImageMarker(d, 0, 6)  # 4x4 data + 1-bit black border
    path = os.path.join(OUT, "aruco_4x4_id0_150mm_LETTER.pdf")
    c = canvas.Canvas(path, pagesize=letter)
    x0 = (W / mm - side) / 2
    y0 = 55
    draw_bits(c, bits, x0, y0, side)
    check_bars(c, 20, 245, horizontal=True)
    check_bars(c, 12, 60, horizontal=False)
    footer(c, [
        "ArUco DICT_4X4_50, ID 0. Black square side = 150 mm. US Letter.",
        "Print at ACTUAL SIZE / 100% (not 'fit to page'). Both 100 mm bars must measure 100 mm.",
        "Measure the black square edge-to-edge on both sides with a steel ruler; use THAT value as marker_length in PnP.",
        "Keep the white margin around the black square (the detector needs it). Mount flat on rigid board.",
    ], y0=14)
    c.showPage()
    c.save()
    return path


def charuco_page():
    W, H = landscape(letter)  # 279.4 x 215.9 mm
    sq, mk = 35.0, 26.0
    nx, ny = 7, 5
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((nx, ny), sq / 1000, mk / 1000, d)
    px_per_mm = 20
    img = board.generateImage((int(nx * sq * px_per_mm), int(ny * sq * px_per_mm)),
                              marginSize=0, borderBits=1)
    path = os.path.join(OUT, "charuco_7x5_35mm_26mm_DICT5x5_LETTER.pdf")
    c = canvas.Canvas(path, pagesize=landscape(letter))
    bw, bh = nx * sq, ny * sq
    x0 = (W / mm - bw) / 2 + 4
    y0 = 18
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    ok, png = cv2.imencode(".png", rgb)
    from io import BytesIO
    c.drawImage(ImageReader(BytesIO(png.tobytes())), x0 * mm, y0 * mm, bw * mm, bh * mm)
    check_bars(c, x0, 200, horizontal=True)
    check_bars(c, x0 - 6, 70, horizontal=False)
    footer(c, [
        f"ChArUco {nx}x{ny} squares, square {sq:.0f} mm, marker {mk:.0f} mm, DICT_5X5_100. US Letter landscape.",
        "Print at ACTUAL SIZE / 100%. Measure 7 squares edge-to-edge and divide by 7 -> square size; measure one marker -> marker size.",
    ], y0=7)
    c.showPage()
    c.save()
    return path, img


def checker_page():
    W, H = landscape(letter)
    sq = 25.0
    nx, ny = 10, 7
    path = os.path.join(OUT, "checkerboard_10x7_25mm_LETTER.pdf")
    c = canvas.Canvas(path, pagesize=landscape(letter))
    x0 = (W / mm - nx * sq) / 2 + 4
    y0 = 18
    c.setFillColorRGB(0, 0, 0)
    for r in range(ny):
        for col in range(nx):
            if (r + col) % 2 == 0:
                c.rect((x0 + col * sq) * mm, (y0 + (ny - 1 - r) * sq) * mm, sq * mm, sq * mm,
                       stroke=0, fill=1)
    check_bars(c, x0, 200, horizontal=True)
    check_bars(c, x0 - 6, 70, horizontal=False)
    footer(c, [
        "Checkerboard 10x7 squares, 25 mm -> pattern size (9, 6) inner corners. US Letter landscape.",
        "Print at ACTUAL SIZE / 100%. Measure 8 squares edge-to-edge and divide by 8 -> square size.",
    ], y0=7)
    c.showPage()
    c.save()
    return path


if __name__ == "__main__":
    for p in [aruco_page(), charuco_page()[0], checker_page()]:
        print("wrote", p)
