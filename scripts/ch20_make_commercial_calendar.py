"""Chapter 20 -- the commercial team's calendar workbook, as it arrives.

Writes data/ch20_commercial_calendar.xlsx: a title row, a note, a blank
row, then the events planned from April 2026. Most dates are Excel dates;
two were typed as text, one of them in day/month/year order, and the
product names carry inconsistent case and spacing -- the state in which
such workbooks usually arrive.
Run from the repository root:  python scripts/ch20_make_commercial_calendar.py
"""
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Font

ROWS = [
    (datetime(2026, 4, 6), "Yogurt bebible", "Pascua", ""),
    ("13/04/2026", "Yogurt bebible", "Promocion", "2x1 en Cumbre e Hiper"),
    (datetime(2026, 4, 13), "Leche saborizada", "promo", ""),
    (datetime(2026, 5, 4), "yogurt bebible ", "Promo", "Dia de las Madres"),
    (datetime(2026, 5, 25), "Queso panela", "Promocion", ""),
    (datetime(2026, 6, 1), "Yogurt Bebible", "Promocion", ""),
    ("2026-06-15", "Crema", "Promocion", "Solo rutas"),
    (datetime(2026, 7, 6), "Yogurt bebible", "Promocion", "Verano"),
]

wb = Workbook()
ws = wb.active
ws.title = "2026"
ws["A1"] = "Calendario comercial 2026 - Lacteos del Bajio"
ws["A1"].font = Font(bold=True, size=13)
ws.merge_cells("A1:D1")
ws["A2"] = "Actualizado 27/03/2026, equipo comercial"
ws.append([])
ws.append(["Semana", "Linea", "Evento", "Comentario"])
for c in "ABCD":
    ws[f"{c}4"].font = Font(bold=True)
for row in ROWS:
    ws.append(list(row))
for r in range(5, 5 + len(ROWS)):
    if isinstance(ws[f"A{r}"].value, datetime):
        ws[f"A{r}"].number_format = "DD/MM/YYYY"
ws.column_dimensions["A"].width = 13
ws.column_dimensions["B"].width = 18
ws.column_dimensions["C"].width = 12
ws.column_dimensions["D"].width = 24
wb.save("data/ch20_commercial_calendar.xlsx")
print("written", len(ROWS), "events")
