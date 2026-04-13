#!/usr/bin/env python3
"""
generate_cursors.py
===================
Procesa el mockup cottagecore de cursores y genera:
  • PNG con transparencia (64×64 por defecto)
  • .cur  compatibles con Windows
  • .ani  animado para el cursor "busy"

Uso:
    python generate_cursors.py input.png
    python generate_cursors.py input.png --debug
    python generate_cursors.py input.png --size 32 --output ./mis_cursores

Dependencias:
    pip install opencv-python Pillow numpy
"""

import argparse
import os
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────────────────────

# Colores del patrón tablero detectados empíricamente en esta imagen:
#   Cuadro CLARO  ≈ BGR [233, 241, 242]  (blanco ligeramente azulado)
#   Cuadro OSCURO ≈ BGR [ 57,  72,  86]  (gris oscuro frío)
# Se usan como referencia global para toda la imagen.
CHECKER_LIGHT_BGR = np.array([233., 241., 242.])
CHECKER_DARK_BGR  = np.array([ 57.,  72.,  86.])

# Posiciones exactas de cada celda en el mockup (x, y, ancho, alto).
# Detectadas mediante análisis de contornos con corners=4 y área ~20 000 px².
CELL_POSITIONS = {
    "normal_select":     (211,  180, 141, 142),
    "link_select":       (497,  180, 142, 142),
    "text_select":       (776,  181, 141, 141),
    "busy":              (1066, 180, 141, 111),  # celda principal de busy
    "precision":         (213,  375, 141, 141),
    "help":              (499,  375, 141, 142),
    "move":              (776,  375, 141, 142),
    "horizontal_resize": (1066, 375, 141, 142),
    "vertical_resize":   (213,  568, 141, 138),
    "diagonal_resize_1": (499,  568, 141, 138),
    "diagonal_resize_2": (776,  568, 141, 138),
    "handwriting":       (1066, 568, 141, 138),
}

# Frames de animación del cursor "busy" (celda principal + frames pequeños a su derecha)
BUSY_FRAME_POSITIONS = [
    (1066, 180, 141, 111),   # frame 0 – grupo grande de hongos
    (1242, 298,  68,  71),   # frame 1 – hongo pequeño solo
    (1318, 193,  90,  99),   # frame 2 – frame mediano
]

# Hotspot relativo (0.0–1.0) aplicado sobre el tamaño de salida final.
HOTSPOT_CONFIG = {
    "normal_select":     (0.10, 0.05),   # punta superior izquierda
    "link_select":       (0.10, 0.05),
    "text_select":       (0.50, 0.50),   # centro
    "busy":              (0.50, 0.50),
    "precision":         (0.50, 0.50),   # cruz → centro
    "help":              (0.10, 0.05),
    "move":              (0.50, 0.50),
    "horizontal_resize": (0.05, 0.50),   # extremo izquierdo
    "vertical_resize":   (0.50, 0.05),   # extremo superior
    "diagonal_resize_1": (0.10, 0.10),
    "diagonal_resize_2": (0.90, 0.10),
    "handwriting":       (0.10, 0.90),   # punta inferior izquierda
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. CARGA DE IMAGEN
# ─────────────────────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """Carga la imagen en BGR. Convierte BGRA → BGR si tiene canal alpha."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"❌ No se pudo leer la imagen: {path}")
        sys.exit(1)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# 2. DETECCIÓN AUTOMÁTICA DE CELDAS (modo genérico)
# ─────────────────────────────────────────────────────────────────────────────

def detect_grid_cells(image_bgr: np.ndarray, debug: bool = False) -> list[tuple]:
    """
    Detecta automáticamente rectángulos con patrón tablero.

    Algoritmo:
      1. Canny sobre imagen en gris.
      2. findContours externo.
      3. Filtra por: 4 esquinas aproximadas, área ~8 000–30 000 px²,
         proporción casi cuadrada, y ≥40% de píxeles brillantes dentro.

    Retorna lista de (x, y, w, h) ordenada izq→der, arriba→abajo.
    """
    gray    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges   = cv2.Canny(blurred, 30, 100)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cells = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area  = w * h
        ratio = w / max(h, 1)

        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

        if len(approx) != 4:
            continue
        if not (8_000 < area < 30_000):
            continue
        if not (0.5 < ratio < 2.0):
            continue

        roi  = image_bgr[y:y+h, x:x+w]
        g    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if (g > 215).sum() / area < 0.40:
            continue

        cells.append((x, y, w, h))

    # Ordenar: por fila (tolerancia 120px) luego por x
    cells.sort(key=lambda c: (round(c[1] / 120) * 10_000 + c[0]))

    if debug:
        dbg = image_bgr.copy()
        for i, (x, y, w, h) in enumerate(cells):
            cv2.rectangle(dbg, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(dbg, str(i), (x+4, y+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite("debug_cells.png", dbg)
        print(f"  [debug] Celdas detectadas: {len(cells)} → debug_cells.png")

    return cells


def calibrate_checker_colors(image_bgr: np.ndarray,
                              cells: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """
    Estima los dos colores del tablero a partir de las esquinas de las celdas
    detectadas. Retorna (checker_light, checker_dark) en BGR float32.

    Si no hay celdas, usa los valores por defecto de este mockup.
    """
    if not cells:
        return CHECKER_LIGHT_BGR.copy(), CHECKER_DARK_BGR.copy()

    all_corner_pixels = []
    for x, y, w, h in cells[:6]:           # usar hasta 6 celdas para calibrar
        offset = 3                          # saltar el borde oscuro de la celda
        bs     = max(8, min(w, h) // 8)
        for sy, ey in [(offset, offset+bs), (h-offset-bs, h-offset)]:
            for sx, ex in [(offset, offset+bs), (w-offset-bs, w-offset)]:
                patch = image_bgr[y+sy:y+ey, x+sx:x+ex]
                if patch.size > 0:
                    all_corner_pixels.append(patch.reshape(-1, 3))

    if not all_corner_pixels:
        return CHECKER_LIGHT_BGR.copy(), CHECKER_DARK_BGR.copy()

    samples = np.vstack(all_corner_pixels).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, _, centers = cv2.kmeans(samples, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

    # Ordenar: el más brillante = light, el más oscuro = dark
    if centers[0].mean() > centers[1].mean():
        return centers[0], centers[1]
    else:
        return centers[1], centers[0]


# ─────────────────────────────────────────────────────────────────────────────
# 3. ELIMINAR FONDO TABLERO → RGBA
# ─────────────────────────────────────────────────────────────────────────────

def remove_checker_background(cell_bgr:     np.ndarray,
                               checker_light: np.ndarray,
                               checker_dark:  np.ndarray,
                               threshold:    int   = 42,
                               smooth_range: int   = 35,
                               close_size:   int   = 11) -> Image.Image:
    """
    Calcula la distancia euclídea de cada píxel a los dos colores del tablero.
    Píxeles cercanos → transparentes. Píxeles lejanos (arte del cursor) → opacos.

    Mejoras específicas para arte cottagecore:
      • Boost de calidez: píxeles con R > B son arte (tonos cálidos marrones/beige).
      • Penalización de frío oscuro: píxeles B > R y oscuros son cuadros oscuros del tablero.
    """
    h, w  = cell_bgr.shape[:2]
    cell  = cell_bgr.astype(np.float32)
    pixels = cell.reshape(-1, 3)

    dist_light = np.sqrt(((pixels - checker_light) ** 2).sum(axis=1))
    dist_dark  = np.sqrt(((pixels - checker_dark)  ** 2).sum(axis=1))
    min_dist   = np.minimum(dist_light, dist_dark).reshape(h, w)

    b = cell[:, :, 0]
    r = cell[:, :, 2]

    # Píxeles con tono cálido (R > B) → arte del cursor, incrementar distancia al fondo
    warm_boost = np.clip(
        (r.astype(np.float32) - b.astype(np.float32) - 5), 0, 255
    ) * 1.5

    # Píxeles fríos oscuros → cuadro oscuro del tablero, reducir distancia al fondo
    cool_dark_mask = (
        (b.astype(np.float32) > r.astype(np.float32) + 5) &
        (r.astype(np.float32) < 120)
    ).astype(np.float32)
    cool_dark_penalty = cool_dark_mask * 60

    effective_dist = min_dist + warm_boost - cool_dark_penalty

    # Convertir a canal alpha
    alpha = np.clip(
        (effective_dist - threshold) * (255.0 / max(smooth_range, 1)), 0, 255
    ).astype(np.uint8)

    # Limpieza binaria
    _, alpha_bin = cv2.threshold(alpha, 50, 255, cv2.THRESH_BINARY)
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    alpha_bin = cv2.morphologyEx(alpha_bin, cv2.MORPH_OPEN,  k_open)
    alpha_bin = cv2.morphologyEx(alpha_bin, cv2.MORPH_CLOSE, k_close)

    # Eliminar islas pequeñas (artefactos)
    num_labels, labels_img, stats, _ = cv2.connectedComponentsWithStats(
        alpha_bin, connectivity=8
    )
    clean_bin = np.zeros_like(alpha_bin)
    areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else []
    if len(areas) > 0:
        max_area = max(areas)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > max(30, max_area * 0.01):
                clean_bin[labels_img == i] = 255

    alpha = alpha * (clean_bin > 0).astype(np.uint8)
    alpha = cv2.GaussianBlur(
        alpha.astype(np.float32), (3, 3), 0.8
    ).astype(np.uint8)

    rgb = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


# ─────────────────────────────────────────────────────────────────────────────
# 4. NORMALIZAR A N×N CENTRADO
# ─────────────────────────────────────────────────────────────────────────────

def normalize_cursor(rgba_img: Image.Image, output_size: int = 64) -> Image.Image:
    """
    Recorta el bounding box del contenido, escala manteniendo proporción
    y centra en un canvas output_size × output_size transparente.
    """
    arr   = np.array(rgba_img)
    alpha = arr[:, :, 3]

    rows = np.any(alpha > 10, axis=1)
    cols = np.any(alpha > 10, axis=0)
    if not rows.any():
        return Image.new("RGBA", (output_size, output_size), (0, 0, 0, 0))

    r_min, r_max = np.where(rows)[0][[0, -1]]
    c_min, c_max = np.where(cols)[0][[0, -1]]
    cropped = rgba_img.crop((c_min, r_min, c_max + 1, r_max + 1))

    margin  = max(2, int(output_size * 0.04))
    max_dim = output_size - 2 * margin
    cw, ch  = cropped.size
    scale   = min(max_dim / max(cw, 1), max_dim / max(ch, 1))
    new_w   = max(1, int(cw * scale))
    new_h   = max(1, int(ch * scale))

    scaled = cropped.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGBA", (output_size, output_size), (0, 0, 0, 0))
    canvas.paste(scaled,
                 ((output_size - new_w) // 2, (output_size - new_h) // 2),
                 scaled)
    return canvas


# ─────────────────────────────────────────────────────────────────────────────
# 5. EXPORTAR .cur
# ─────────────────────────────────────────────────────────────────────────────

def create_cur_file(png_path: Path, cur_path: Path,
                    hotspot_x: int, hotspot_y: int):
    """
    Escribe un archivo .cur de Windows desde un PNG RGBA.

    Formato: ICO/CUR con una imagen de 32bpp (XOR bitmap + AND mask 1bpp).
    El hotspot se almacena en los campos wPlanes / wBitCount del directorio.
    """
    cur_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(str(png_path)).convert("RGBA")
    w, h = img.size
    arr  = np.array(img)[::-1].copy()          # flip vertical (BMP bottom-up)

    # AND mask (1 bit por píxel, 1 = transparente)
    alpha    = arr[:, :, 3]
    row_size = ((w + 31) // 32) * 4            # alineado a 4 bytes
    and_rows = []
    for row in alpha:
        bits   = (row < 128).astype(np.uint8)
        padded = np.zeros(row_size * 8, dtype=np.uint8)
        padded[:w] = bits
        and_rows.append(np.packbits(padded)[:row_size].tobytes())
    and_mask = b"".join(and_rows)

    # XOR bitmap (BGRA 32 bpp)
    bgra     = arr[:, :, [2, 1, 0, 3]].copy()
    xor_data = bgra.tobytes()

    # BitmapInfoHeader (40 bytes); biHeight = 2*h para incluir la máscara AND
    bih = struct.pack("<IiiHHIIiiII",
                      40, w, h * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    image_data = bih + xor_data + and_mask

    # Entrada de directorio (16 bytes)
    dir_entry = struct.pack(
        "<BBBBHHIi",
        w if w < 256 else 0,
        h if h < 256 else 0,
        0, 0,
        hotspot_x,          # wPlanes  → hotspot X
        hotspot_y,          # wBitCount → hotspot Y
        len(image_data),
        6 + 16,             # offset = header + 1 entrada de directorio
    )

    header = struct.pack("<HHH", 0, 2, 1)  # reserved=0, type=2 (CUR), count=1
    with open(str(cur_path), "wb") as f:
        f.write(header + dir_entry + image_data)


# ─────────────────────────────────────────────────────────────────────────────
# 6. EXPORTAR .ani (cursor animado)
# ─────────────────────────────────────────────────────────────────────────────

def _png_to_cur_bytes(png_path: Path, hotspot_x: int, hotspot_y: int) -> bytes:
    """Convierte un PNG a bytes de formato CUR/ICO en memoria (para .ani)."""
    img = Image.open(str(png_path)).convert("RGBA")
    w, h = img.size
    arr  = np.array(img)[::-1].copy()

    alpha    = arr[:, :, 3]
    row_size = ((w + 31) // 32) * 4
    and_rows = []
    for row in alpha:
        bits   = (row < 128).astype(np.uint8)
        padded = np.zeros(row_size * 8, dtype=np.uint8)
        padded[:w] = bits
        and_rows.append(np.packbits(padded)[:row_size].tobytes())
    and_mask = b"".join(and_rows)

    bgra       = arr[:, :, [2, 1, 0, 3]].copy()
    bih        = struct.pack("<IiiHHIIiiII", 40, w, h*2, 1, 32, 0, 0, 0, 0, 0, 0)
    image_data = bih + bgra.tobytes() + and_mask

    dir_entry  = struct.pack("<BBBBHHIi",
                             w if w < 256 else 0, h if h < 256 else 0, 0, 0,
                             hotspot_x, hotspot_y, len(image_data), 6 + 16)
    header     = struct.pack("<HHH", 0, 2, 1)
    return header + dir_entry + image_data


def create_ani_file(png_paths: list, ani_path: Path,
                    hotspot_x: int = 0, hotspot_y: int = 0,
                    display_rate: int = 6):
    """
    Crea un archivo .ANI (RIFF ACON) con múltiples frames.
    display_rate: unidades de 1/60 s (6 ≈ 10 fps, 3 ≈ 20 fps).
    """
    ani_path.parent.mkdir(parents=True, exist_ok=True)
    frames_data = [_png_to_cur_bytes(Path(p), hotspot_x, hotspot_y) for p in png_paths]
    n = len(frames_data)

    # Chunk anih (36 bytes)
    anih = struct.pack("<IIIIIIIIII",
                       36, n, n, 0, 0, 32, 1, display_rate, 0x3, 0)

    # LIST FRAM
    fram_content = b""
    for fd in frames_data:
        aligned      = fd + (b"\x00" if len(fd) % 2 else b"")
        fram_content += b"icon" + struct.pack("<I", len(fd)) + aligned
    list_chunk = (b"LIST"
                  + struct.pack("<I", len(b"FRAM" + fram_content))
                  + b"FRAM" + fram_content)

    # Chunks finales
    anih_chunk   = b"anih" + struct.pack("<I", 36) + anih
    rate_data    = struct.pack(f"<{n}I", *([display_rate] * n))
    rate_chunk   = b"rate" + struct.pack("<I", len(rate_data)) + rate_data
    riff_content = b"ACON" + anih_chunk + list_chunk + rate_chunk
    riff         = b"RIFF" + struct.pack("<I", len(riff_content)) + riff_content

    with open(str(ani_path), "wb") as f:
        f.write(riff)


# ─────────────────────────────────────────────────────────────────────────────
# 7. DEBUG
# ─────────────────────────────────────────────────────────────────────────────

def save_debug_grid(processed: dict, output_path: str):
    """Guarda una cuadrícula de todos los cursores procesados (fondo blanco)."""
    names  = list(processed.keys())
    cols_n = 4
    rows_n = (len(names) + cols_n - 1) // cols_n
    cell_s = 72
    pad    = 6

    grid = Image.new("RGB", (cols_n * cell_s, rows_n * cell_s), (255, 255, 255))
    for i, name in enumerate(names):
        col, row = i % cols_n, i // cols_n
        cursor   = processed[name]
        # Compositar sobre blanco
        bg = Image.new("RGBA", cursor.size, (255, 255, 255, 255))
        bg.paste(cursor, (0, 0), cursor)
        thumb = bg.convert("RGB").resize(
            (cell_s - 2*pad, cell_s - 2*pad), Image.LANCZOS
        )
        grid.paste(thumb, (col * cell_s + pad, row * cell_s + pad))

    grid.save(output_path)
    print(f"  [debug] Cuadrícula guardada: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. PIPELINE PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────

def process_cursor_pack(image_path:  str,
                        output_dir:  str  = "./output",
                        cursor_size: int  = 64,
                        debug:       bool = False,
                        auto_detect: bool = False):
    """
    Pipeline completo:
      1. Cargar imagen
      2. Detectar o usar posiciones conocidas de celdas
      3. Eliminar fondo tablero con calibración de colores
      4. Normalizar cada cursor a cursor_size × cursor_size
      5. Exportar PNG, .cur y .ani
    """
    out_png = Path(output_dir) / "png"
    out_cur = Path(output_dir) / "cur"
    out_ani = Path(output_dir) / "ani"
    for d in [out_png, out_cur, out_ani]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n📂 Cargando imagen: {image_path}")
    img = load_image(image_path)
    ih, iw = img.shape[:2]
    print(f"   {iw} × {ih} px")

    # ── Detectar o usar posiciones conocidas ─────────────────────────────
    if auto_detect:
        print("\n🔍 Detectando celdas automáticamente...")
        cells = detect_grid_cells(img, debug=debug)
        print(f"   {len(cells)} celda(s) encontrada(s)")
        if not cells:
            print("❌ Sin celdas detectadas. Usa --no-auto para posiciones fijas.")
            sys.exit(1)
        # Calibrar colores del tablero desde las celdas detectadas
        checker_light, checker_dark = calibrate_checker_colors(img, cells)
        print(f"   Tablero claro: BGR {checker_light.astype(int)}")
        print(f"   Tablero oscuro: BGR {checker_dark.astype(int)}")
        # Asignar nombres a las celdas en orden de lectura
        cursor_names = list(CELL_POSITIONS.keys())
        cell_map = {
            cursor_names[i]: (c[0], c[1], c[2], c[3])
            for i, c in enumerate(cells) if i < len(cursor_names)
        }
    else:
        print("\n📌 Usando posiciones calibradas para esta imagen.")
        cell_map = CELL_POSITIONS
        checker_light = CHECKER_LIGHT_BGR.copy()
        checker_dark  = CHECKER_DARK_BGR.copy()

    # ── Procesar cada cursor ─────────────────────────────────────────────
    print("\n✂️  Procesando cursores...")
    processed = {}

    for idx, (name, (cx, cy, cw, ch)) in enumerate(cell_map.items()):
        cell  = img[cy:cy+ch, cx:cx+cw]
        rgba  = remove_checker_background(cell, checker_light, checker_dark)
        norm  = normalize_cursor(rgba, cursor_size)
        processed[name] = norm

        png_path = out_png / f"{name}.png"
        norm.save(str(png_path))

        hx_r, hy_r = HOTSPOT_CONFIG.get(name, (0.5, 0.5))
        hx = int(hx_r * cursor_size)
        hy = int(hy_r * cursor_size)

        if name != "busy":
            create_cur_file(png_path, out_cur / f"{name}.cur", hx, hy)

        print(f"   [{idx+1:2d}/{len(cell_map)}] ✓ {name}")

    # ── Frames de busy + ANI ─────────────────────────────────────────────
    print("\n🎞  Generando animación busy...")
    frame_pngs = []
    hx_b = int(HOTSPOT_CONFIG["busy"][0] * cursor_size)
    hy_b = int(HOTSPOT_CONFIG["busy"][1] * cursor_size)

    for fi, (fx, fy, fw, fh) in enumerate(BUSY_FRAME_POSITIONS):
        cell  = img[fy:fy+fh, fx:fx+fw]
        rgba  = remove_checker_background(cell, checker_light, checker_dark)
        norm  = normalize_cursor(rgba, cursor_size)
        fp    = out_png / f"busy_frame_{fi:02d}.png"
        norm.save(str(fp))
        frame_pngs.append(fp)
        print(f"   ✓ busy_frame_{fi:02d}.png")

    create_cur_file(frame_pngs[0], out_cur / "busy.cur", hx_b, hy_b)
    create_ani_file(frame_pngs, out_ani / "busy.ani", hx_b, hy_b)
    print("   ✓ busy.cur  ✓ busy.ani")

    # ── Debug grid ───────────────────────────────────────────────────────
    if debug:
        grid_path = str(Path(output_dir) / "debug_preview.png")
        save_debug_grid(processed, grid_path)

    # ── Resumen ──────────────────────────────────────────────────────────
    n_cur = len(list(out_cur.glob("*.cur")))
    n_png = len(list(out_png.glob("*.png")))
    print(f"\n✅ Completado: {n_png} PNG  |  {n_cur} CUR  |  1 ANI")
    print(f"   PNG → {out_png}")
    print(f"   CUR → {out_cur}")
    print(f"   ANI → {out_ani}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Genera cursores PNG/.cur/.ani desde un mockup cottagecore"
    )
    parser.add_argument("image",
                        help="Ruta de la imagen de entrada (ej: input.png)")
    parser.add_argument("--output", "-o", default="./output",
                        help="Carpeta de salida (default: ./output)")
    parser.add_argument("--size", "-s", type=int, default=64,
                        help="Tamaño de salida en píxeles (default: 64)")
    parser.add_argument("--debug", "-d", action="store_true",
                        help="Guardar debug_cells.png y debug_preview.png")
    parser.add_argument("--auto-detect", action="store_true",
                        help="Detectar celdas automáticamente en lugar de usar "
                             "las posiciones calibradas (útil para otras imágenes)")
    args = parser.parse_args()

    process_cursor_pack(
        image_path  = args.image,
        output_dir  = args.output,
        cursor_size = args.size,
        debug       = args.debug,
        auto_detect = args.auto_detect,
    )


if __name__ == "__main__":
    main()
