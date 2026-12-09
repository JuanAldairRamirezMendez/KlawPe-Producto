from __future__ import annotations

from io import BytesIO
from datetime import datetime, timezone
from typing import List, Tuple, Optional, Dict, Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable
)

from backend.api.schemas import ForecastResponse
from backend.domain.analysis_service import DayAnalysis, verdict as verdict_fn


# Colores corporativos
COLOR_PRIMARY = HexColor("#1B4F72")      # Azul oscuro
COLOR_SECONDARY = HexColor("#2E86C1")    # Azul medio
COLOR_GREEN = HexColor("#27AE60")        # Verde favorable
COLOR_YELLOW = HexColor("#F39C12")       # Amarillo precaución
COLOR_RED = HexColor("#E74C3C")          # Rojo desfavorable
COLOR_LIGHT_GREY = HexColor("#F2F3F4")
COLOR_DARK_GREY = HexColor("#5D6D7E")
COLOR_WHITE = white


def get_level_color(level: int) -> HexColor:
    """Retorna color según nivel de riesgo."""
    return {0: COLOR_GREEN, 1: COLOR_YELLOW, 2: COLOR_RED}.get(level, COLOR_DARK_GREY)


def get_level_label(level: int) -> str:
    return {0: "FAVORABLE", 1: "PRECAUCIÓN", 2: "DESFAVORABLE"}.get(level, "DESCONOCIDO")


def format_hour(h: int) -> str:
    return f"{h:02d}:00"


def generate_forecast_pdf(
    forecast: ForecastResponse,
    analyses: List[Tuple[str, DayAnalysis]],
    obra: Optional[Dict[str, Any]],
    mix: float,
) -> bytes:
    """Genera PDF del reporte de vaciado para 3 días."""
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2*cm,
        rightMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
    )

    styles = getSampleStyleSheet()

    # Estilos personalizados
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=22,
        leading=26,
        textColor=COLOR_PRIMARY,
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )

    subtitle_style = ParagraphStyle(
        "CustomSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        leading=14,
        textColor=COLOR_DARK_GREY,
        spaceAfter=20,
        alignment=TA_CENTER,
    )

    heading_style = ParagraphStyle(
        "CustomHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=COLOR_PRIMARY,
        spaceBefore=16,
        spaceAfter=8,
        fontName="Helvetica-Bold",
        borderWidth=0,
        borderPadding=0,
    )

    subheading_style = ParagraphStyle(
        "CustomSubHeading",
        parent=styles["Heading3"],
        fontSize=11,
        leading=14,
        textColor=COLOR_SECONDARY,
        spaceBefore=10,
        spaceAfter=6,
        fontName="Helvetica-Bold",
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=13,
        textColor=black,
        spaceAfter=4,
    )

    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=COLOR_DARK_GREY,
        alignment=TA_CENTER,
        spaceBefore=20,
        fontName="Helvetica-Oblique",
    )

    story = []

    # ─── PORTADA / HEADER ────────────────────────────────────────────
    story.append(Paragraph("VACIADO ANDINO", title_style))
    story.append(Paragraph("Reporte Meteorológico para Vaciado de Concreto", subtitle_style))

    # Línea divisoria
    story.append(HRFlowable(width="100%", thickness=2, color=COLOR_PRIMARY, spaceAfter=16))

    # ─── INFO GENERAL ────────────────────────────────────────────────
    issued_dt = datetime.fromisoformat(forecast.issued_at.replace("Z", "+00:00"))
    fecha_emision = issued_dt.strftime("%d/%m/%Y %H:%M UTC")

    info_data = [
        ["Parámetro", "Valor"],
        ["Fecha de emisión", fecha_emision],
        ["Fuente local", forecast.source_local],
        ["Fuente GFS", forecast.source_gfs],
        ["Estado del pronóstico", forecast.status.upper()],
        ["Temperatura de mezcla", f"{mix:.1f} °C"],
    ]

    if obra:
        info_data.insert(1, ["Obra", obra.get("name", "—")])
        info_data.insert(2, ["Ubicación", obra.get("location", "—")])
        info_data.insert(3, ["Elemento", obra.get("element", "—")])
        info_data.insert(4, ["Coordenadas", f"{obra.get('lat', '—')}, {obra.get('lng', '—')} ({obra.get('alt', '—')} m s.n.m.)"])

    info_table = Table(info_data, colWidths=[5*cm, 12*cm])
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COLOR_PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), COLOR_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 10),
        ("BACKGROUND", (0, 1), (-1, -1), COLOR_LIGHT_GREY),
        ("TEXTCOLOR", (0, 1), (-1, -1), black),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 1), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, COLOR_DARK_GREY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 16))

    # ─── RESUMEN EJECUTIVO ───────────────────────────────────────────
    story.append(Paragraph("RESUMEN EJECUTIVO (3 DÍAS)", heading_style))
    story.append(HRFlowable(width="100%", thickness=1, color=COLOR_SECONDARY, spaceAfter=8))

    # Tabla resumen
    summary_headers = ["Fecha", "Ventana Recomendada", "Nivel", "Riesgo Frío", "Evap. Máx (kg/m²/h)", "Veredicto"]
    summary_rows = [summary_headers]

    for date_str, analysis in analyses:
        best = analysis.best

        if best:
            ventana = f"{format_hour(best.start)}–{format_hour(best.end)}"
            nivel_label = get_level_label(best.level)
            
            # Calcular veredicto para la ventana óptima
            v = verdict_fn(analysis.rows, best.start, 3)
            verdict_label = get_level_label(v.level)
        else:
            ventana = "—"
            nivel_label = "SIN DATOS"
            verdict_label = "—"

        # Riesgo frío: horas < 5°C en horario laboral (6-18)
        cold_hours = sum(1 for r in analysis.rows if 6 <= r.h <= 18 and r.t < 5)
        cold_risk = "ALTO" if cold_hours >= 3 else ("MEDIO" if cold_hours >= 1 else "BAJO")

        evap_max = max((r.e for r in analysis.rows), default=0)

        summary_rows.append([
            date_str,
            ventana,
            nivel_label,
            cold_risk,
            f"{evap_max:.2f}",
            verdict_label,
        ])

    summary_table = Table(summary_rows, colWidths=[2.5*cm, 3*cm, 2.5*cm, 2.2*cm, 3*cm, 2.8*cm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COLOR_PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), COLOR_WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, COLOR_DARK_GREY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    # Colorear celdas de nivel
    for i, (date_str, analysis) in enumerate(analyses):
        row_idx = i + 1
        best = analysis.best
        if best:
            color = get_level_color(best.level)
            summary_table.setStyle(TableStyle([
                ("TEXTCOLOR", (2, row_idx), (2, row_idx), color),
                ("FONTNAME", (2, row_idx), (2, row_idx), "Helvetica-Bold"),
            ]))

    story.append(summary_table)
    story.append(Spacer(1, 16))

    # ─── DETALLE POR DÍA ─────────────────────────────────────────────
    for day_idx, (date_str, analysis) in enumerate(analyses):
        if day_idx > 0:
            story.append(PageBreak())

        story.append(Paragraph(f"DETALLE — {date_str}", heading_style))
        story.append(HRFlowable(width="100%", thickness=1, color=COLOR_SECONDARY, spaceAfter=8))

        # Ventana recomendada
        best = analysis.best

        if best:
            story.append(Paragraph(
                f"<b>Ventana óptima:</b> {format_hour(best.start)}–{format_hour(best.end)}  "
                f"(nivel: <font color='{get_level_color(best.level).hexval()}'><b>{get_level_label(best.level)}</b></font>, "
                f"score: {best.score:.1f})",
                body_style,
            ))
            
            # Calcular veredicto para la ventana óptima
            v = verdict_fn(analysis.rows, best.start, 3)
            # Generar razón basada en los factores
            reasons = []
            if v.cold >= 2:
                reasons.append(f"Temperatura mínima {v.min_t:.1f}°C < 5°C (riesgo congelación)")
            elif v.cold == 1:
                reasons.append(f"Temperatura mínima {v.min_t:.1f}°C < 8°C (precaución frío)")
            if v.ev >= 2:
                reasons.append(f"Evaporación máxima {v.max_e:.2f} kg/m²/h > 1.0 (riesgo fisuración)")
            elif v.ev == 1:
                reasons.append(f"Evaporación máxima {v.max_e:.2f} kg/m²/h > 0.5 (precaución evaporación)")
            if v.max_w > 20:
                reasons.append(f"Viento máximo {v.max_w:.1f} km/h > 20 (riesgo evaporación/seguridad)")
            reason_text = "; ".join(reasons) if reasons else "Condiciones dentro de umbrales"
            story.append(Paragraph(f"<b>Veredicto general:</b> <font color='{get_level_color(v.level).hexval()}'><b>{get_level_label(v.level)}</b></font> — {reason_text}", body_style))
        else:
            story.append(Paragraph("<b>Ventana óptima:</b> No hay ventana favorable en el día", body_style))
            story.append(Paragraph("<b>Veredicto general:</b> <font color='{}'><b>SIN DATOS</b></font>".format(get_level_color(1).hexval()), body_style))
        story.append(Spacer(1, 8))

        # Tabla horaria (solo 6-18 para ahorrar espacio)
        story.append(Paragraph("Condiciones Horarias (06:00–18:00)", subheading_style))

        hour_headers = ["Hora", "Temp (°C)", "HR (%)", "Viento (km/h)", "Evap (kg/m²/h)", "Frío", "Nivel"]
        hour_rows = [hour_headers]
        hour_row_index: dict[int, int] = {}

        for row in analysis.rows:
            if 6 <= row.h <= 18:
                cold_flag = "⚠" if row.t < 5 else ""
                level_label = get_level_label(row.level)
                hour_row_index[row.h] = len(hour_rows)
                hour_rows.append([
                    format_hour(row.h),
                    f"{row.t:.1f}",
                    f"{row.rh:.0f}",
                    f"{row.w:.1f}",
                    f"{row.e:.3f}",
                    cold_flag,
                    level_label,
                ])

        hour_table = Table(hour_rows, colWidths=[1.8*cm, 2*cm, 1.8*cm, 2.2*cm, 2.5*cm, 1.2*cm, 2.5*cm])
        hour_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_SECONDARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), COLOR_WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, COLOR_DARK_GREY),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLOR_WHITE, COLOR_LIGHT_GREY]),
        ]))
        # Colorear columna de nivel
        for row in analysis.rows:
            idx = hour_row_index.get(row.h)
            if idx is not None:
                color = get_level_color(row.level)
                hour_table.setStyle(TableStyle([
                    ("TEXTCOLOR", (6, idx), (6, idx), color),
                    ("FONTNAME", (6, idx), (6, idx), "Helvetica-Bold"),
                ]))
        story.append(hour_table)
        story.append(Spacer(1, 10))

        # Top 5 ventanas
        story.append(Paragraph("Top 5 Ventanas de 3h (score ascendente = mejor)", subheading_style))
        win_headers = ["Rank", "Inicio", "Fin", "Temp Mín", "Evap Prom", "Nivel", "Score"]
        win_rows = [win_headers]

        for rank, w in enumerate(analysis.ranking[:5], 1):
            win_rows.append([
                str(rank),
                format_hour(w.start),
                format_hour(w.end),
                f"{w.t_min:.1f}",
                f"{w.e_avg:.3f}",
                get_level_label(w.level),
                f"{w.score:.1f}",
            ])

        win_table = Table(win_rows, colWidths=[1*cm, 1.8*cm, 1.8*cm, 2*cm, 2.5*cm, 2.5*cm, 1.5*cm])
        win_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COLOR_PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), COLOR_WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, COLOR_DARK_GREY),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLOR_WHITE, COLOR_LIGHT_GREY]),
        ]))
        # Colorear columna nivel
        for rank, w in enumerate(analysis.ranking[:5], 1):
            color = get_level_color(w.level)
            win_table.setStyle(TableStyle([
                ("TEXTCOLOR", (5, rank), (5, rank), color),
                ("FONTNAME", (5, rank), (5, rank), "Helvetica-Bold"),
            ]))
        story.append(win_table)

    # ─── NOTA DE RESPONSABILIDAD ─────────────────────────────────────
    story.append(Spacer(1, 20))
    story.append(HRFlowable(width="100%", thickness=1, color=COLOR_DARK_GREY, spaceAfter=10))

    disclaimer_text = (
        "<b>NOTA DE RESPONSABILIDAD</b><br/><br/>"
        "Este reporte se genera automáticamente a partir de datos del servicio Open-Meteo "
        "(modelo GFS/NOAA) corregidos por gradiente adiabático seco (~6.5 °C/km) para la "
        "altitud indicada. La predicción meteorológica tiene incertidumbre intrínseca que "
        "aumenta con el horizonte temporal.<br/><br/>"
        "Los umbrales de decisión (riesgo frío &lt; 5 °C, evaporación &gt; 0.5/1.0 kg/m²/h) "
        "siguen la guía ACI 305R para clima cálido/frío, pero <b>no sustituyen el juicio "
        "de ingeniería en obra</b>. El contratista/residente es responsable de verificar "
        "condiciones in situ antes y durante el vaciado, y de adoptar medidas de protección "
        "(cubiertas, enfriamiento, retardantes, viento) según normativa local y especificaciones "
        "del proyecto.<br/><br/>"
        "Vaciado Andino no asume responsabilidad por decisiones operativas basadas exclusivamente "
        "en este reporte. Úselo como apoyo técnico, no como única fuente de decisión."
    )
    story.append(Paragraph(disclaimer_text, disclaimer_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"Generado por Vaciado Andino — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", disclaimer_style))

    # Construir PDF
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes