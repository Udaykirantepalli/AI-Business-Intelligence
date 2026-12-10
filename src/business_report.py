"""Business performance report text and PDF export."""
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def build_report_text(context):
    if not context.get("available"):
        return "Upload valid business data to generate a report."
    lines = ["AI Business Intelligence — Performance Report", "", "Business overview",
             f"Valid sales rows: {context.get('valid_sales_rows', 0)}",
             f"Date range: {context.get('date_range') or 'Not available'}",
             f"Products: {context.get('product_count') if context.get('product_count') is not None else 'Not provided'}",
             f"Orders: {context.get('order_count') if context.get('order_count') is not None else 'Not provided'}",
             f"Revenue: {context.get('total_revenue', 0):,.2f}"]
    if context.get("cost_available"):
        lines += [f"Mapped row costs: {context['total_cost']:,.2f}",
                  f"Estimated gross profit before other expenses: {context['estimated_gross_profit']:,.2f}"]
    else:
        lines.append("Cost and profit: unavailable because no cost column was mapped.")
    lines += ["", "Revenue performance", f"Recent monthly direction: {context.get('recent_monthly_direction', 'unavailable')}."]
    forecast = context.get("forecast") or {}
    if forecast:
        lines.append(f"Selected walk-forward model: {forecast.get('selected_model') or forecast.get('best_model_by_holdout_mae') or 'unavailable'} using {forecast.get('selection_metric') or 'validation'}.")
        lines.append(f"Validation status: {forecast.get('reliability', 'not available')}; origins: {forecast.get('validation_origins', 0)}.")
        selected_metrics = next((m for m in (forecast.get("metrics") or [])
                                 if m.get("Model") == forecast.get("selected_model")), None)
        if selected_metrics:
            lines.append("Walk-forward errors: " + ", ".join(
                f"{key} {selected_metrics.get(key)}" for key in ("MAE", "RMSE", "R²", "WAPE (%)")) + ".")
        if forecast.get("warning"):
            lines.append(f"Forecast limitation: {forecast['warning']}")
    else:
        lines.append("Forecast results are unavailable.")
    inventory = context.get("inventory")
    lines += ["", "Inventory analysis", (f"{inventory['products_requiring_reorder']} products have a suggested reorder based on recent demand and stock values." if inventory else "Product-level inventory results unavailable; check mapped product, quantity, and stock fields.")]
    if inventory and inventory.get("purchase_cost_available"):
        lines.append(f"Rough estimated purchase cost for listed reorder amounts: {inventory['estimated_purchase_cost']:,.2f}, based on historical row costs per unit; this is not a supplier quote.")
    staffing = context.get("staffing")
    lines += ["", "Staffing analysis", (f"Estimated {staffing['workers']} workers at entered capacity; average workload {staffing['monthly_workload']:,.1f} {staffing['workload_label']} per month. This is an assumption-based estimate." if staffing else "Staffing estimate unavailable.")]
    budget = context.get("budget")
    lines += ["", "Budget analysis", (f"Forecast revenue: {budget['forecast_revenue']:,.2f}; planned allocation: {budget['planned_budget']:,.2f}." if budget and budget.get("allocation_percent") is not None else "No budget allocation was provided.")]
    if budget and budget.get("available_budget") is not None:
        lines.append(f"Available budget: {budget['available_budget']:,.2f}.")
        if budget.get("budget_remaining") is not None:
            lines.append(f"Estimated utilization: {budget['budget_utilization_percent']:.1f}%; remaining after estimated costs: {budget['budget_remaining']:,.2f}.")
    if budget and not budget.get("cost_estimate_available"):
        lines.append("Expenses and remaining budget cannot be assessed without mapped costs and an available budget.")
    lines += ["", "Risks and recommended actions",
              "Treat model outputs as estimates. Validate seasonal factors, supplier lead times, staffing capacity, and actual expenses before committing resources."]
    if context.get("recent_monthly_direction") == "decreased":
        lines.append("Revenue risk: recent monthly revenue decreased; review product and demand changes before expanding spending.")
    if inventory and inventory.get("products_requiring_reorder", 0) > 0:
        lines.append(f"Inventory action: review {inventory['products_requiring_reorder']} suggested reorder(s) against real stock and supplier lead times.")
    if budget and budget.get("budget_remaining") is not None and budget["budget_remaining"] < 0:
        lines.append("Budget risk: estimated costs exceed the entered available budget; validate cost coverage before approval.")
    if not context.get("stock_available"):
        lines.append("Map current stock to calculate reorder quantities and stock shortage risks.")
    if not context.get("cost_available"):
        lines.append("Map row costs and a real available budget before making profit or budget decisions.")
    return "\n".join(lines)


def create_pdf_report(context):
    text = build_report_text(context)
    stream = BytesIO()
    doc = SimpleDocTemplate(stream, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=18*mm, bottomMargin=18*mm, title="Business Performance Report")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], textColor=colors.HexColor("#172554"), alignment=TA_LEFT))
    styles.add(ParagraphStyle(name="ReportHeading", parent=styles["Heading2"], textColor=colors.HexColor("#5B21B6"), spaceBefore=9, spaceAfter=4))
    story = []
    for line in text.splitlines():
        safe = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") or "&#160;"
        if line == "AI Business Intelligence — Performance Report":
            story.append(Paragraph(safe, styles["ReportTitle"]))
        elif line in {"Business overview", "Revenue performance", "Inventory analysis", "Staffing analysis", "Budget analysis", "Risks and recommended actions"}:
            story.append(Paragraph(safe, styles["ReportHeading"]))
        else:
            story.append(Paragraph(safe, styles["BodyText"]))
            story.append(Spacer(1, 3))
    doc.build(story)
    return stream.getvalue()
